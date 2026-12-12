"""Build the fixed image-space checker guides used for FLUX2 completion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from emma.preprocessing.context import TargetPreprocessContext


def _rgb(text: str) -> np.ndarray:
    value = np.asarray([int(item) for item in text.split(",")], dtype=np.float32)
    if value.shape != (3,) or np.any(value < 0) or np.any(value > 255):
        raise ValueError(f"invalid RGB value: {text!r}")
    return value


def _style_tone(path: Path) -> np.ndarray:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    maximum = rgb.max(axis=-1)
    saturation = maximum - rgb.min(axis=-1)
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    foreground = (maximum < 0.94) & (luma > 0.22) & (luma < 0.86)
    samples = rgb[foreground & (saturation > 0.025)]
    if samples.shape[0] < 200:
        samples = rgb[foreground]
    if samples.shape[0] == 0:
        samples = rgb.reshape(-1, 3)
    sample_luma = (
        0.2126 * samples[:, 0]
        + 0.7152 * samples[:, 1]
        + 0.0722 * samples[:, 2]
    )
    low, high = np.percentile(sample_luma, [25, 75])
    keep = (sample_luma >= low) & (sample_luma <= high)
    if keep.sum() > 100:
        samples = samples[keep]
    return np.clip(np.median(samples, axis=0) * 255.0, 0.0, 255.0)


def compose_checker_views(context: TargetPreprocessContext) -> None:
    """Keep the original front and guide FLUX on incomplete areas of each side."""
    paths, recipe = context.paths, context.recipe
    render_dir = paths.checker_mask_views
    alpha_dir = render_dir / "_mesh_alpha"
    paths.checker_views.mkdir(parents=True, exist_ok=True)
    tone = _style_tone(paths.final_front)
    tone_luma = max(float(0.2126 * tone[0] + 0.7152 * tone[1] + 0.0722 * tone[2]), 1e-4)
    dark = _rgb(recipe.checker_dark)
    light = _rgb(recipe.checker_light)
    checker = None
    for path in sorted(paths.reference_views.glob("00000_*.png")):
        name = path.name
        base = Image.open(path).convert("RGB")
        output_path = paths.checker_views / name
        if name == f"00000_{recipe.front_id:02d}.png":
            base.save(output_path)
            continue
        rendered = Image.open(render_dir / name).convert("RGB").resize(
            base.size, Image.Resampling.BILINEAR
        )
        alpha_path = alpha_dir / name
        if not alpha_path.is_file():
            raise FileNotFoundError(alpha_path)
        alpha = Image.open(alpha_path).convert("L").resize(
            base.size, Image.Resampling.BILINEAR
        )
        base_array = np.asarray(base, dtype=np.float32)
        rendered_array = np.asarray(rendered, dtype=np.float32)
        alpha_array = np.asarray(alpha, dtype=np.float32) / 255.0
        mask = (rendered_array.max(axis=-1) > 112.0) & (alpha_array > 0.04)
        if checker is None or checker.shape[:2] != mask.shape:
            yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
            grid = (xx // recipe.checker_size + yy // recipe.checker_size) % 2
            checker = np.where(grid[..., None], light, dark)
        luma = (
            0.2126 * base_array[..., 0]
            + 0.7152 * base_array[..., 1]
            + 0.0722 * base_array[..., 2]
        )
        toned = np.clip(tone.reshape(1, 1, 3) * (luma[..., None] / tone_luma), 0, 255)
        underpaint = base_array.copy()
        underpaint[mask] = (
            underpaint[mask] * (1.0 - recipe.checker_underpaint_alpha)
            + toned[mask] * recipe.checker_underpaint_alpha
        )
        underpaint[mask] = (
            underpaint[mask] * (1.0 - recipe.checker_alpha) + checker[mask] * recipe.checker_alpha
        )
        Image.fromarray(np.clip(underpaint, 0, 255).astype(np.uint8)).save(output_path)
