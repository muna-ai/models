#
#   Muna
#   Copyright © 2026 NatML Inc. All Rights Reserved.
#

# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["huggingface_hub", "muna", "torch", "transformers==5.15.0"]
# ///

from muna import compile, BatchConfig, Parameter, Sandbox
from muna.beta import Annotations, TorchToSGLangInferenceMetadata
from muna.beta.openai import EmbeddingCreateResponse
from numpy import ndarray
from PIL import Image
from torch import inference_mode
from torch.nn.functional import normalize
from transformers import AutoTokenizer, CLIPImageProcessorPil, CLIPModel, CLIPProcessor
from typing import Annotated
import torch

CHECKPOINT = "openai/clip-vit-large-patch14"
REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"

model = CLIPModel.from_pretrained(
    CHECKPOINT,
    revision=REVISION,
    dtype=torch.float32,
    use_safetensors=True
).eval()
tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, revision=REVISION)
image_processor = CLIPImageProcessorPil.from_pretrained(CHECKPOINT, revision=REVISION)
processor = CLIPProcessor(image_processor=image_processor, tokenizer=tokenizer)
VISION_TOKENS_PER_IMAGE = (model.config.vision_config.image_size // model.config.vision_config.patch_size) ** 2 + 1

@compile(
    tag="@openai/clip-vit-large-patch14",
    description="Embed images and text in CLIP ViT-L/14's shared 768-dimensional space.",
    access="public",
    sandbox=Sandbox()
        .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
        .pip_install("huggingface_hub", "transformers==5.15.0"),
    metadata=[
        TorchToSGLangInferenceMetadata(
            model=model,
            compute_architecture="sm_100"
        )
    ]
)
@inference_mode()
def clip_vit_large_patch14(
    *,
    texts: Annotated[
        list[str],
        Annotations.EmbeddingTexts(
            context_length=77,
            description="Up to 8 texts of at most 77 tokens. Provide images or texts, exclusively.",
            batch=BatchConfig(mode="dynamic", capacity=8)
        )
    ] = [],
    images: Annotated[
        list[Image.Image],
        Annotations.EmbeddingImages(
            description="Up to 8 images. Provide images or texts, exclusively.",
            batch=BatchConfig(mode="dynamic", capacity=8)
        )
    ] = [],
) -> tuple[
    Annotated[
        ndarray,
        Parameter.Embedding(description="Normalized embeddings with shape (N, 768).")
    ],
    Annotated[
        EmbeddingCreateResponse.Usage,
        Parameter.Generic(description="Token usage.")
    ]
]:
    """
    Embed text and images with OpenAI CLIP ViT (L).
    """
    # Require texts or images but not both
    if not images and not texts:
        raise ValueError("Provide at least one image or text")
    if images and texts:
        raise ValueError("Provide images or texts, exclusively")
    if len(images) > 8 or len(texts) > 8:
        raise ValueError("CLIP accepts at most 8 images and 8 texts per call")
    # Prepare inputs
    inputs = processor(
        text=texts or None,
        images=images or None,
        padding=True,
        truncation=False, 
        return_tensors="pt"
    )
    if texts and inputs["input_ids"].shape[1] > 77:
        raise ValueError("CLIP text exceeds 77 tokens including BOS/EOT; truncation is disabled")
    # Embed
    features = (
        model.get_image_features(inputs["pixel_values"])
        if images
        else model.get_text_features(inputs["input_ids"], inputs["attention_mask"])
    )
    # Normalize
    embeddings = normalize(features.pooler_output, p=2, dim=-1).cpu().numpy()
    # Count usage
    prompt_tokens = (
        int(inputs["attention_mask"].sum())
        if texts
        else VISION_TOKENS_PER_IMAGE * len(images)
    )
    usage = EmbeddingCreateResponse.Usage(
        prompt_tokens=prompt_tokens,
        total_tokens=prompt_tokens
    )
    # Return
    return embeddings, usage
