#!/usr/bin/env python
"""Derive the fixed inward-release UV masks while protecting ears and eyes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Let consensus invade inward across a former hard-protect boundary.")
    parser.add_argument("--clean-mask", required=True)
    parser.add_argument("--outside-update-mask", required=True)
    parser.add_argument("--base-texture", required=True)
    parser.add_argument("--width", type=float, default=24.0)
    parser.add_argument("--uv-masks", default="")
    parser.add_argument("--exclude-release-keys", default="")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def load_mask(path: str | Path, size: tuple[int, int]) -> np.ndarray:
    image = Image.open(path).convert("L")
    if image.size != size:
        image = image.resize(size, Image.Resampling.NEAREST)
    return np.asarray(image, dtype=np.uint8) > 127


def save_mask(value: np.ndarray, path: Path) -> None:
    Image.fromarray(value.astype(np.uint8) * 255, mode="L").save(path)


def save_weight(value: np.ndarray, path: Path) -> None:
    Image.fromarray(np.clip(value * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="L").save(path)


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    with Image.open(args.base_texture) as image:
        atlas_size = image.size
    clean = load_mask(args.clean_mask, atlas_size)
    outside = load_mask(args.outside_update_mask, atlas_size) & (~clean)
    width = max(float(args.width), 1.0)

    # Release only the clean texels that face the existing outside-update region.
    # Clean boundaries facing non-surface atlas space stay protected.
    distance_to_outside = ndimage.distance_transform_edt(~outside)
    released_candidate = clean & (distance_to_outside <= width)
    exclude_keys = [value.strip() for value in str(args.exclude_release_keys).split(",") if value.strip()]
    excluded_release = np.zeros_like(released_candidate)
    if exclude_keys:
        if not args.uv_masks:
            raise ValueError("--uv-masks is required when --exclude-release-keys is set")
        assets = np.load(args.uv_masks)
        for key in exclude_keys:
            if key not in assets:
                raise KeyError(f"UV mask key not found: {key}")
            value = np.asarray(assets[key], dtype=bool)
            if value.shape != released_candidate.shape:
                value = np.asarray(Image.fromarray(value.astype(np.uint8) * 255, mode="L").resize(atlas_size, Image.Resampling.NEAREST), dtype=np.uint8) > 127
            excluded_release |= value
    released = released_candidate & (~excluded_release)
    core = clean & (~released)
    expanded_checker = outside | released

    # The newly released strip blends from zero at the core boundary to one at
    # the former clean/outside boundary. The old outside region stays fully open.
    distance_from_core = ndimage.distance_transform_edt(~core)
    linear = np.clip((distance_from_core - 1.0) / width, 0.0, 1.0)
    smoothstep = linear * linear * (3.0 - 2.0 * linear)
    consensus_weight = outside.astype(np.float64)
    consensus_weight[released] = smoothstep[released]
    consensus_weight[core] = 0.0

    save_mask(core, output / "core_clean_front_protect_mask.png")
    save_mask(expanded_checker, output / "expanded_checker_update_mask.png")
    save_weight(consensus_weight, output / f"inward_release_consensus_update_w{int(round(width))}.png")


if __name__ == "__main__":
    main()
