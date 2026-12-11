#!/usr/bin/env python
"""Build the protected clean-front UV region for texture completion."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


SURFACE_KEYS = ("skin", "scalp", "neck", "ears", "eyeballs", "teeth")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert sparse front UV coverage into one clean logical front-region mask."
    )
    parser.add_argument("--raw-coverage", required=True)
    parser.add_argument("--base-texture", required=True)
    parser.add_argument("--uv-masks", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-component-pixels", type=int, default=3000)
    parser.add_argument("--closing-iterations", type=int, default=8)
    parser.add_argument("--opening-iterations", type=int, default=2)
    parser.add_argument("--smooth-sigma", type=float, default=4.0)
    parser.add_argument("--smooth-threshold", type=float, default=0.5)
    return parser.parse_args()


def load_mask(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    image = Image.open(path).convert("L")
    if size is not None and image.size != size:
        image = image.resize(size, Image.Resampling.NEAREST)
    return np.asarray(image, dtype=np.uint8) >= 128


def save_mask(mask: np.ndarray, path: Path) -> None:
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


def remove_small_components(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    labels, component_count = ndimage.label(mask)
    if component_count == 0:
        return mask.astype(bool)
    sizes = np.bincount(labels.reshape(-1))
    keep_ids = np.flatnonzero(sizes >= int(min_pixels))
    keep_ids = keep_ids[keep_ids != 0]
    return np.isin(labels, keep_ids)


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw_path = Path(args.raw_coverage)
    base_path = Path(args.base_texture)
    uv_masks_path = Path(args.uv_masks)
    for path in (raw_path, base_path, uv_masks_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    with Image.open(base_path) as image:
        atlas_size = image.size
    raw = load_mask(raw_path, atlas_size)
    assets = np.load(uv_masks_path)
    missing = [key for key in SURFACE_KEYS if key not in assets]
    if missing:
        raise KeyError(f"Missing UV surface keys: {missing}")
    surface = np.zeros(raw.shape, dtype=bool)
    for key in SURFACE_KEYS:
        value = np.asarray(assets[key], dtype=bool)
        if value.shape != raw.shape:
            raise ValueError(f"UV mask {key} has shape {value.shape}, expected {raw.shape}")
        surface |= value

    clipped = raw & surface
    seed = remove_small_components(clipped, int(args.min_component_pixels))
    closed = ndimage.binary_closing(seed, iterations=int(args.closing_iterations))
    filled = ndimage.binary_fill_holes(closed)
    opened = ndimage.binary_opening(filled, iterations=int(args.opening_iterations))
    opened = remove_small_components(opened, int(args.min_component_pixels))
    smoothed = ndimage.gaussian_filter(opened.astype(np.float32), sigma=float(args.smooth_sigma))
    clean = smoothed >= float(args.smooth_threshold)
    clean = ndimage.binary_fill_holes(clean)
    clean = remove_small_components(clean, int(args.min_component_pixels))

    # Keep the hard protect region inside the semantic head surface, but permit
    # filled eye/mouth holes that are enclosed by the main front component.
    filled_only = clean & (~surface)
    enclosed = filled_only & ndimage.binary_fill_holes(surface)
    clean = (clean & surface) | enclosed
    clean = remove_small_components(clean, int(args.min_component_pixels))

    save_mask(clean, output / "clean_front_region_mask.png")
    save_mask(surface & ~clean, output / "outside_clean_front_update_mask.png")


if __name__ == "__main__":
    main()
