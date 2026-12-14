"""Convert the dense frontal projection into the protected refit input."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from emma.preprocessing.context import TargetPreprocessContext


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def save_rgb(array: np.ndarray, path: Path) -> None:
    image = np.clip(array * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(image, mode="RGB").save(path)


def prepare_dense_front(context: TargetPreprocessContext) -> None:
    """Feather only the observed texels, leaving the base texture outside them."""
    paths = context.paths
    base = load_rgb(paths.initial_texture)
    hard = load_rgb(paths.projected_texture)
    raw_coverage = np.asarray(Image.open(paths.front_projection_coverage).convert("L"), dtype=np.float32) / 255.0
    raw_coverage = (raw_coverage >= 0.5).astype(np.float32)

    blurred = np.asarray(
        Image.fromarray((raw_coverage * 255.0 + 0.5).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(context.recipe.dense_front_feather_sigma)
        ),
        dtype=np.float32,
    ) / 255.0
    feather_weight = raw_coverage * blurred
    dense = base * (1.0 - feather_weight[..., None]) + hard * feather_weight[..., None]

    save_rgb(dense, paths.dense_front_texture)
