"""Build the fixed image-space checker guides used for FLUX2 completion."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import nvdiffrast.torch as dr
import torch
from PIL import Image
from optimization_full_gs_confidence_canonical_mvc import canonical_mvc_load_textured_obj

from emma.preprocessing.context import TARGET_PREPROCESS_RECIPE
from emma.preprocessing.tools.texture import fitted_views, load_atlas
from emma.rendering.mesh import MeshProjection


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


def pixels(image):
    """Keep the 8-bit rounding used for the checker thresholds and the FLUX input."""
    return image.mul(255).add_(0.5).clamp_(0, 255).byte().permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def compose_checker_views(args):
    """Project the color atlas and completion mask through the same side camera."""
    recipe = TARGET_PREPROCESS_RECIPE
    gaussians, cameras = fitted_views(args, recipe.side_camera_ids)
    if len(cameras) != 17:
        raise ValueError("Expected the calibrated front and 16 side cameras")
    device = gaussians._xyz.device
    mesh = canonical_mvc_load_textured_obj(args.texture_obj, device=device)
    color = load_atlas(args.color, device, recipe.texture_size)
    checker = load_atlas(args.checker, device, recipe.texture_size)
    renderer = dr.RasterizeCudaContext()
    tone = _style_tone(args.front_image)
    tone_luma = max(float(0.2126 * tone[0] + 0.7152 * tone[1] + 0.0722 * tone[2]), 1e-4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, camera in enumerate(cameras[1:], 1):
        view = MeshProjection(renderer, mesh, gaussians.verts, camera)
        base = pixels(view.rgb(color)).astype(np.float32)
        mask = (pixels(view.rgb(checker)).max(axis=-1) > 112) & (pixels(view.alpha)[..., 0] / 255 > 0.04)
        yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
        grid = (xx // recipe.checker_size + yy // recipe.checker_size) % 2
        gray = np.where(grid[mask, None], recipe.checker_light, recipe.checker_dark).astype(np.float32)
        luma = 0.2126 * base[..., 0] + 0.7152 * base[..., 1] + 0.0722 * base[..., 2]
        toned = np.clip(tone * (luma[mask, None] / tone_luma), 0, 255)
        base[mask] = base[mask] * (1 - recipe.checker_underpaint_alpha) + toned * recipe.checker_underpaint_alpha
        base[mask] = base[mask] * (1 - recipe.checker_alpha) + gray * recipe.checker_alpha
        image = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
        image.save(args.output_dir / f"00000_{index:02d}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-path", "checkpoint", "texture-obj", "vhap-param", "front-image",
                 "front-camera-json", "motion-npz", "motion-fields", "checker", "color"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ga-timestep", type=int, required=True)
    compose_checker_views(parser.parse_args())
