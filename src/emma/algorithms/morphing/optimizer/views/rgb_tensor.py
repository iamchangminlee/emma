"""RouteCore RGB target image loading and CUDA tensor conversion."""

from __future__ import annotations

from PIL import Image
from torchvision.transforms import ToTensor


def load_rgb_tensor_resized(path, width, height):
    image = Image.open(path).convert("RGB")
    if image.size != (int(width), int(height)):
        image = image.resize((int(width), int(height)), Image.Resampling.LANCZOS)
    return ToTensor()(image).to("cuda")


__all__ = ["load_rgb_tensor_resized"]
