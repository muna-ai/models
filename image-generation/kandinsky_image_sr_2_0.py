#
#   Muna
#   Copyright © 2026 NatML Inc. All Rights Reserved.
#

# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#     "muna", "diffusers==0.41.0", "torch==2.11.0", "transformers==5.20.0", "pillow",
#     "kandinsky-image-sr @ https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/resolve/fd69872c1725fb570b66cdcfbfb4c767c9a4be92/python/kandinsky_image_sr-1.1.1-py3-none-any.whl#sha256=a2612f105f81d3eda5b1b1de3550bc2862e07a51309a6ab9e2043339757eb18d"
# ]
# ///

from diffusers import AutoencoderKL
from kandinsky_image_sr import KandinskyImageSRBakedTransformer3DModel, KandinskyImageSRPipeline
from muna import compile, Parameter, Sandbox
from muna.beta import Annotations, DiffusersToSGLangInferenceMetadata
from os import environ
from PIL import Image
import torch
from typing import Annotated

CHECKPOINT = "kandinskylab/Kandinsky-ImageSR-2.0"
REVISION = "2b5a3acd2f42c87d9a5125c51cc15a47e21bffe2"
PUBLISHER_RUNTIME = (
    "kandinsky-image-sr @ https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/resolve/"
    "fd69872c1725fb570b66cdcfbfb4c767c9a4be92/python/kandinsky_image_sr-1.1.1-py3-none-any.whl"
    "#sha256=a2612f105f81d3eda5b1b1de3550bc2862e07a51309a6ab9e2043339757eb18d"
)

def _create_pipeline() -> KandinskyImageSRPipeline:
    """
    Construct the Kandinsky pipeline on meta (skip weight downloads).
    Set `IMAGESR_LOAD_WEIGHTS=1` environment to load the weights.
    """
    if environ.get("IMAGESR_LOAD_WEIGHTS") == "1":
        return KandinskyImageSRPipeline.from_pretrained(
            CHECKPOINT,
            revision=REVISION,
            dtype=torch.bfloat16
        ).to("cuda" if torch.cuda.is_available() else "cpu")
    pipeline_config = KandinskyImageSRPipeline.load_config(CHECKPOINT, revision=REVISION)
    transformer_config = KandinskyImageSRBakedTransformer3DModel.load_config(
        CHECKPOINT,
        subfolder="transformer",
        revision=REVISION
    )
    vae_config = AutoencoderKL.load_config(CHECKPOINT, subfolder="vae", revision=REVISION)
    with torch.device("meta"):
        transformer = KandinskyImageSRBakedTransformer3DModel.from_config(transformer_config).to(dtype=torch.bfloat16)
        vae = AutoencoderKL.from_config(vae_config).to(dtype=torch.bfloat16)
    return KandinskyImageSRPipeline.from_config(
        pipeline_config,
        transformer=transformer,
        vae=vae
    )

# Create pipeline
pipe = _create_pipeline()
pipe.register_to_config(_name_or_path=CHECKPOINT, _commit_hash=REVISION)

@compile(
    tag="@kandinskylab/kandinsky-imagesr-2.0",
    access="public",
    sandbox=Sandbox()
        .pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cpu")
        .pip_install("diffusers==0.41.0", "transformers==5.20.0", "pillow", PUBLISHER_RUNTIME),
    metadata=[
        DiffusersToSGLangInferenceMetadata(
            pipeline=pipe,
            compute_architecture="sm_100",
            max_batch_size=1
        )
    ]
)
def kandinsky_image_sr_2_0(
    images: Annotated[
        list[Image.Image],
        Annotations.ChatImages(description="Exactly one image to enhance or upscale.")
    ],
    *,
    prompt: Annotated[
        str,
        Annotations.ImagePrompt(description="Accepted for image API compatibility; ignored.")
    ] = "",
    upscale_factor: Annotated[int, Parameter.Numeric(
        description="Upscale factor: 1, 2 or 4.",
        min=1,
        max=4
    )] = 4,
    creativity: Annotated[int, Parameter.Numeric(
        description="Detail reconstruction strength.",
        min=0,
        max=8
    )] = 4
) -> Annotated[
    list[Image.Image],
    Parameter.Generic(description="Restored RGB image.")
]:
    """
    Enhance or upscale an image with Kandinsky ImageSR 2.0.
    """
    if len(images) != 1:
        raise ValueError("ImageSR requires exactly one input image")
    return pipe(
        image=images[0].convert("RGB"),
        upscale_factor=upscale_factor,
        creativity=creativity
    ).images
