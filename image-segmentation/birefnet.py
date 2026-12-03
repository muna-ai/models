#
#   Muna
#   Copyright © 2026 NatML Inc. All Rights Reserved.
#

# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#     "einops", "kornia", "muna", "timm", "torch==2.11.0",
#     "torchvision==0.26.0", "transformers==5.12.1"
# ]
# ///

from muna import compile, Parameter, Sandbox
from muna.beta import Annotations, TorchToSGLangInferenceMetadata
from PIL import Image
from torch import float16, inference_mode
from torch.nn.functional import interpolate
from torchvision.transforms import functional as F
from transformers import AutoModelForImageSegmentation
from typing import Annotated

model = AutoModelForImageSegmentation.from_pretrained(
    "ZhengPeng7/BiRefNet",
    revision="e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",
    trust_remote_code=True,
    dtype=float16,
    use_safetensors=True
).eval()

@compile(
    tag="@zhengpeng7/birefnet",
    access="public",
    sandbox=Sandbox()
        .pip_install("torch==2.11.0", "torchvision==0.26.0", index_url="https://download.pytorch.org/whl/cpu")
        .pip_install("einops", "kornia", "timm", "transformers==5.12.1"),
    metadata=[
        TorchToSGLangInferenceMetadata(
            model=model,
            compute_architecture="sm_100"
        )
    ]
)
@inference_mode()
def birefnet(
    images: Annotated[
        list[Image.Image],
        Annotations.ChatImages(description="Exactly one image whose background will be removed.")
    ],
    *,
    prompt: Annotated[
        str,
        Annotations.ImagePrompt(description="Accepted for image edit API compatibility; ignored.")
    ] = ""
) -> Annotated[
    list[Image.Image],
    Parameter.Generic(description="Image with a transparent background, at the original resolution.")
]:
    """
    Remove an image background with BiRefNet.
    """
    # Check input length
    if len(images) != 1:
        raise ValueError("BiRefNet requires exactly one input image")
    # Preprocess
    image = images[0].convert("RGB")
    pixels = F.to_tensor(image)[None]
    pixels = interpolate(
        pixels,
        size=(1024, 1024),
        mode="bilinear",
        align_corners=True
    )
    pixels = F.normalize(
        pixels,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
    # Predict
    logits = model(pixels.half())[-1]
    # Apply alpha
    alpha = logits.float().sigmoid()
    alpha = interpolate(
        alpha,
        size=(image.height, image.width),
        mode="bilinear",
        align_corners=True
    )
    result = image.convert("RGBA")
    result.putalpha(F.to_pil_image(alpha[0]))
    # Return
    return [result]
