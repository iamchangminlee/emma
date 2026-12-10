"""Qualified grayscale image loading for RouteCore."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def load_gray_tensor_resized(path, width, height):
    image = Image.open(path).convert("L")
    if image.size != (int(width), int(height)):
        image = image.resize((int(width), int(height)), Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None].to("cuda")


__all__ = ["load_gray_tensor_resized"]
