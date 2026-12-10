#!/usr/bin/env python
"""Derive the fixed inward-release UV masks while protecting ears and eyes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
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


def overlay(base: np.ndarray, mask: np.ndarray, color: tuple[float, float, float], alpha: float) -> Image.Image:
    value = base.copy()
    value[mask] = value[mask] * (1.0 - alpha) + np.asarray(color, dtype=np.float32) * alpha
    return Image.fromarray(np.clip(value, 0, 255).astype(np.uint8), mode="RGB")


def fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (255, 255, 255))
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    base_image = Image.open(args.base_texture).convert("RGB")
    base = np.asarray(base_image, dtype=np.float32)
    clean = load_mask(args.clean_mask, base_image.size)
    outside = load_mask(args.outside_update_mask, base_image.size) & (~clean)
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
                value = np.asarray(Image.fromarray(value.astype(np.uint8) * 255, mode="L").resize(base_image.size, Image.Resampling.NEAREST), dtype=np.uint8) > 127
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

    core_path = output / "core_clean_front_protect_mask.png"
    released_path = output / "released_clean_boundary_band.png"
    checker_path = output / "expanded_checker_update_mask.png"
    consensus_path = output / f"inward_release_consensus_update_w{int(round(width))}.png"
    save_mask(core, core_path)
    save_mask(released, released_path)
    save_mask(expanded_checker, checker_path)
    save_weight(consensus_weight, consensus_path)

    clean_overlay = overlay(base, clean, (20, 90, 255), 0.58)
    released_overlay = overlay(base, released, (255, 210, 0), 0.78)
    core_overlay = overlay(base, core, (20, 90, 255), 0.58)
    weight_overlay_arr = base * (1.0 - 0.68 * consensus_weight[..., None]) + np.asarray([255, 35, 20], dtype=np.float32) * (0.68 * consensus_weight[..., None])
    weight_overlay = Image.fromarray(np.clip(weight_overlay_arr, 0, 255).astype(np.uint8), mode="RGB")
    clean_overlay.save(output / "original_clean_overlay.png")
    released_overlay.save(output / "released_boundary_overlay.png")
    core_overlay.save(output / "core_protect_overlay.png")
    weight_overlay.save(output / "inward_consensus_weight_overlay.png")

    items = [
        ("original clean protect", clean_overlay),
        (f"released inward boundary, width={width:g}", released_overlay),
        ("remaining hard core protect", core_overlay),
        ("consensus weight: inward ramp + outside full", weight_overlay),
    ]
    tile = (520, 600)
    canvas = Image.new("RGB", (len(items) * tile[0], tile[1] + 34), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(items):
        x = index * tile[0]
        draw.text((x + 8, 10), label, fill=(0, 0, 0))
        canvas.paste(fit(image, tile), (x, 34))
    review_path = output / "inward_release_mask_review.png"
    canvas.save(review_path)

    summary = {
        "definition": "consensus invades width texels into old clean mask; hard outside remains weight 1",
        "width": width,
        "original_clean_texels": int(clean.sum()),
        "released_clean_boundary_texels": int(released.sum()),
        "exclude_release_keys": exclude_keys,
        "excluded_candidate_release_texels": int((released_candidate & excluded_release).sum()),
        "remaining_core_protect_texels": int(core.sum()),
        "outside_full_update_texels": int(outside.sum()),
        "expanded_checker_texels": int(expanded_checker.sum()),
        "fractional_consensus_texels": int(((consensus_weight > 0.0) & (consensus_weight < 1.0)).sum()),
        "core_update_overlap_nonzero": int((core & (consensus_weight > 0.0)).sum()),
        "outputs": {
            "core_protect": str(core_path),
            "released_band": str(released_path),
            "expanded_checker": str(checker_path),
            "consensus_weight": str(consensus_path),
            "review": str(review_path),
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
