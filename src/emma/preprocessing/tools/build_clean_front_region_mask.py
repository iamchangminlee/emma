#!/usr/bin/env python
"""Build the protected clean-front UV region for texture completion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage


SURFACE_KEYS = ("skin", "scalp", "neck", "ears", "eyeballs", "teeth")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert sparse front UV coverage into one clean logical front-region mask."
    )
    parser.add_argument("--raw-coverage", required=True)
    parser.add_argument("--base-texture", required=True)
    parser.add_argument("--source-obj", required=True)
    parser.add_argument("--uv-masks", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-component-pixels", type=int, default=3000)
    parser.add_argument("--closing-iterations", type=int, default=8)
    parser.add_argument("--opening-iterations", type=int, default=2)
    parser.add_argument("--smooth-sigma", type=float, default=4.0)
    parser.add_argument("--smooth-threshold", type=float, default=0.5)
    parser.add_argument("--feather-width", type=float, default=4.0)
    return parser.parse_args()


def load_mask(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    image = Image.open(path).convert("L")
    if size is not None and image.size != size:
        image = image.resize(size, Image.Resampling.NEAREST)
    return np.asarray(image, dtype=np.uint8) >= 128


def save_mask(mask: np.ndarray, path: Path) -> None:
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


def save_weight(weight: np.ndarray, path: Path) -> None:
    Image.fromarray(np.clip(weight * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="L").save(path)


def remove_small_components(mask: np.ndarray, min_pixels: int) -> tuple[np.ndarray, list[int]]:
    labels, component_count = ndimage.label(mask)
    if component_count == 0:
        return mask.astype(bool), []
    sizes = np.bincount(labels.reshape(-1))
    keep_ids = np.flatnonzero(sizes >= int(min_pixels))
    keep_ids = keep_ids[keep_ids != 0]
    cleaned = np.isin(labels, keep_ids)
    kept_sizes = sorted((int(sizes[index]) for index in keep_ids), reverse=True)
    return cleaned, kept_sizes


def component_stats(mask: np.ndarray) -> dict[str, object]:
    labels, count = ndimage.label(mask)
    sizes = np.bincount(labels.reshape(-1))[1:]
    return {
        "pixels": int(mask.sum()),
        "fraction": float(mask.mean()),
        "components": int(count),
        "largest_components": sorted((int(value) for value in sizes), reverse=True)[:16],
    }


def overlay(base: np.ndarray, mask: np.ndarray, color: tuple[float, float, float], alpha: float) -> Image.Image:
    color_np = np.asarray(color, dtype=np.float32)[None, None, :]
    weight = mask.astype(np.float32)[..., None] * float(alpha)
    image = base * (1.0 - weight) + color_np * weight
    return Image.fromarray(np.clip(image * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")


def make_binary_visualization(mask: np.ndarray, surface: np.ndarray) -> np.ndarray:
    image = np.full((*mask.shape, 3), 0.08, dtype=np.float32)
    update = surface & (~mask)
    image[update] = np.asarray((0.95, 0.12, 0.08), dtype=np.float32)
    image[mask] = np.asarray((0.03, 0.34, 1.0), dtype=np.float32)
    return image


def write_obj_with_texture(source_obj: Path, output_obj: Path, output_mtl: Path, texture_name: str) -> None:
    lines: list[str] = []
    wrote = False
    for line in source_obj.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("mtllib "):
            if not wrote:
                lines.append(f"mtllib {output_mtl.name}")
                wrote = True
            continue
        lines.append(line)
    if not wrote:
        lines.insert(0, f"mtllib {output_mtl.name}")
    output_obj.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output_mtl.write_text(
        "newmtl Material\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nd 1\nillum 1\n"
        f"map_Kd {texture_name}\n",
        encoding="utf-8",
    )


def make_panel(items: list[tuple[str, Image.Image]], output: Path) -> None:
    tile = 480
    label_height = 30
    columns = 3
    rows = (len(items) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile, rows * (tile + label_height)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(items):
        row, column = divmod(index, columns)
        x = column * tile
        y = row * (tile + label_height)
        draw.text((x + 8, y + 8), label, fill=(0, 0, 0))
        canvas.paste(image.resize((tile, tile), Image.Resampling.LANCZOS), (x, y + label_height))
    canvas.save(output)


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw_path = Path(args.raw_coverage)
    base_path = Path(args.base_texture)
    source_obj = Path(args.source_obj)
    uv_masks_path = Path(args.uv_masks)
    for path in (raw_path, base_path, source_obj, uv_masks_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    base_image = Image.open(base_path).convert("RGB")
    base = np.asarray(base_image, dtype=np.float32) / 255.0
    raw = load_mask(raw_path, base_image.size)
    assets = np.load(uv_masks_path)
    missing = [key for key in SURFACE_KEYS if key not in assets]
    if missing:
        raise KeyError(f"Missing UV surface keys: {missing}")
    surface = np.zeros(raw.shape, dtype=bool)
    for key in SURFACE_KEYS:
        value = np.asarray(assets[key], dtype=bool)
        if value.shape != raw.shape:
            value = load_mask(
                Path(args.uv_masks),
                base_image.size,
            )
        surface |= value

    clipped = raw & surface
    seed, seed_sizes = remove_small_components(clipped, int(args.min_component_pixels))
    closed = ndimage.binary_closing(seed, iterations=int(args.closing_iterations))
    filled = ndimage.binary_fill_holes(closed)
    opened = ndimage.binary_opening(filled, iterations=int(args.opening_iterations))
    opened, _ = remove_small_components(opened, int(args.min_component_pixels))
    smoothed = ndimage.gaussian_filter(opened.astype(np.float32), sigma=float(args.smooth_sigma))
    clean = smoothed >= float(args.smooth_threshold)
    clean = ndimage.binary_fill_holes(clean)
    clean, clean_sizes = remove_small_components(clean, int(args.min_component_pixels))

    # Keep the hard protect region inside the semantic head surface, but permit
    # filled eye/mouth holes that are enclosed by the main front component.
    filled_only = clean & (~surface)
    enclosed = filled_only & ndimage.binary_fill_holes(surface)
    clean = (clean & surface) | enclosed
    clean, clean_sizes = remove_small_components(clean, int(args.min_component_pixels))

    inverse = surface & (~clean)
    added = clean & (~raw)
    removed = raw & (~clean)
    distance_inside = ndimage.distance_transform_edt(clean)
    feather = np.clip(distance_inside / max(float(args.feather_width), 1.0e-6), 0.0, 1.0)

    clean_path = output / "clean_front_region_mask.png"
    inverse_path = output / "outside_clean_front_update_mask.png"
    feather_path = output / "clean_front_region_feather_weight.png"
    save_mask(raw, output / "raw_front_coverage_mask.png")
    save_mask(surface, output / "valid_head_surface_mask.png")
    save_mask(seed, output / "major_supported_seed_mask.png")
    save_mask(clean, clean_path)
    save_mask(inverse, inverse_path)
    save_mask(added, output / "filled_inside_clean_region.png")
    save_mask(removed, output / "discarded_raw_fragments.png")
    save_weight(feather, feather_path)

    raw_overlay = overlay(base, raw, (0.0, 1.0, 0.1), 0.55)
    clean_overlay = overlay(base, clean, (0.0, 0.25, 1.0), 0.58)
    update_overlay = overlay(base, inverse, (1.0, 0.08, 0.02), 0.58)
    added_overlay = overlay(base, added, (0.0, 1.0, 1.0), 0.72)
    removed_overlay = overlay(base, removed, (1.0, 0.0, 0.8), 0.85)
    raw_overlay.save(output / "raw_front_coverage_overlay.png")
    clean_overlay.save(output / "clean_front_region_overlay.png")
    update_overlay.save(output / "outside_clean_front_update_overlay.png")
    added_overlay.save(output / "filled_inside_clean_region_overlay.png")
    removed_overlay.save(output / "discarded_raw_fragments_overlay.png")

    raw_visualization = make_binary_visualization(raw, surface)
    clean_visualization = make_binary_visualization(clean, surface)
    raw_visualization_path = output / "raw_mask_visualization_texture.png"
    clean_visualization_path = output / "clean_mask_visualization_texture.png"
    Image.fromarray(np.clip(raw_visualization * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB").save(
        raw_visualization_path
    )
    Image.fromarray(np.clip(clean_visualization * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB").save(
        clean_visualization_path
    )
    write_obj_with_texture(
        source_obj,
        output / "raw_mask_visualization_mesh.obj",
        output / "raw_mask_visualization_mesh.mtl",
        raw_visualization_path.name,
    )
    write_obj_with_texture(
        source_obj,
        output / "clean_mask_visualization_mesh.obj",
        output / "clean_mask_visualization_mesh.mtl",
        clean_visualization_path.name,
    )

    make_panel(
        [
            ("base texture", base_image),
            ("raw raster-splat coverage", raw_overlay),
            ("major supported components", overlay(base, seed, (0.0, 1.0, 0.1), 0.58)),
            ("clean front region (blue)", clean_overlay),
            ("newly filled interior (cyan)", added_overlay),
            ("outside clean region / update (red)", update_overlay),
        ],
        output / "clean_front_region_uv_review.png",
    )

    summary = {
        "definition": (
            "clean_front = smooth(fill_holes(close(large(raw_front AND valid_head_surface))))"
        ),
        "raw_coverage": str(raw_path),
        "base_texture": str(base_path),
        "uv_masks": str(uv_masks_path),
        "surface_keys": list(SURFACE_KEYS),
        "parameters": {
            "min_component_pixels": int(args.min_component_pixels),
            "closing_iterations": int(args.closing_iterations),
            "opening_iterations": int(args.opening_iterations),
            "smooth_sigma": float(args.smooth_sigma),
            "smooth_threshold": float(args.smooth_threshold),
            "feather_width": float(args.feather_width),
        },
        "raw": component_stats(raw),
        "clipped_to_surface": component_stats(clipped),
        "major_seed": {**component_stats(seed), "kept_sizes": seed_sizes},
        "clean": {**component_stats(clean), "kept_sizes": clean_sizes},
        "outside_clean_update": component_stats(inverse),
        "filled_inside_pixels": int(added.sum()),
        "discarded_raw_pixels": int(removed.sum()),
        "outputs": {
            "clean_mask": str(clean_path),
            "inverse_update_mask": str(inverse_path),
            "feather_weight": str(feather_path),
            "uv_review": str(output / "clean_front_region_uv_review.png"),
            "raw_visualization_obj": str(output / "raw_mask_visualization_mesh.obj"),
            "clean_visualization_obj": str(output / "clean_mask_visualization_mesh.obj"),
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
