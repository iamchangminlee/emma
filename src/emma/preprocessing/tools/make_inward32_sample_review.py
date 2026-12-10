#!/usr/bin/env python
"""Compare base and final UV/renders for the inward-release recipe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Review one generic inward-release texture completion run.")
    p.add_argument("--sample-label", required=True)
    p.add_argument("--base-texture", required=True)
    p.add_argument("--final-texture", required=True)
    p.add_argument("--original-clean-mask", required=True)
    p.add_argument("--core-protect-mask", required=True)
    p.add_argument("--released-band-mask", required=True)
    p.add_argument("--uv-masks", required=True)
    p.add_argument("--mask-review", required=True)
    p.add_argument("--checker-sheet", required=True)
    p.add_argument("--flux-compare", required=True)
    p.add_argument("--base-render-dir", required=True)
    p.add_argument("--final-render-dir", required=True)
    p.add_argument("--output-dir", required=True)
    return p.parse_args()


def fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (255, 255, 255))
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def panel(items: list[tuple[str, Image.Image]], size: tuple[int, int], output: Path) -> None:
    canvas = Image.new("RGB", (len(items) * size[0], size[1] + 34), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(items):
        x = index * size[0]
        draw.text((x + 8, 10), label, fill=(0, 0, 0))
        canvas.paste(fit(image, size), (x, 34))
    canvas.save(output)


def rgb(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def mask(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8) > 127


def light_stats(texture: np.ndarray, region: np.ndarray) -> dict[str, float]:
    value = texture.astype(np.float32) / 255.0
    luma = 0.2126 * value[..., 0] + 0.7152 * value[..., 1] + 0.0722 * value[..., 2]
    selected = luma[region]
    if not selected.size:
        return {"mean_luma": 0.0, "p90_luma": 0.0, "pixels_luma_gt_0_78": 0}
    return {
        "mean_luma": float(selected.mean()),
        "p90_luma": float(np.percentile(selected, 90)),
        "pixels_luma_gt_0_78": int((selected > 0.78).sum()),
    }


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    base = rgb(args.base_texture)
    final = rgb(args.final_texture)
    original_clean = mask(args.original_clean_mask)
    core = mask(args.core_protect_mask)
    released = mask(args.released_band_mask)
    if base.shape != final.shape:
        raise ValueError(f"texture size mismatch: {base.shape} vs {final.shape}")
    diff = np.abs(final.astype(np.int16) - base.astype(np.int16)).max(axis=-1)
    assets = np.load(args.uv_masks)
    clean_ears_eyes = original_clean & (
        np.asarray(assets["ears"], dtype=bool) | np.asarray(assets["eyeballs"], dtype=bool)
    )

    texture_panel = output / "texture_base_vs_inward32.png"
    diff_vis = np.repeat(np.clip(diff * 6, 0, 255).astype(np.uint8)[..., None], 3, axis=-1)
    panel(
        [
            ("base: dense front + no-mask refit", Image.fromarray(base)),
            ("final: inward32, clean ears/eyes locked", Image.fromarray(final)),
            ("abs RGB max diff x6", Image.fromarray(diff_vis)),
        ],
        (640, 640),
        texture_panel,
    )

    base_render = Path(args.base_render_dir)
    final_render = Path(args.final_render_dir)
    front_panel = output / "front_base_vs_inward32.png"
    panel(
        [
            ("base actual mesh front", Image.open(base_render / "_mesh_rendered" / "00000_00.png")),
            ("final inward32 actual mesh front", Image.open(final_render / "_mesh_rendered" / "00000_00.png")),
        ],
        (480, 700),
        front_panel,
    )
    multiview_panel = output / "multiview_base_vs_inward32.png"
    panel(
        [
            ("base actual 17-view", Image.open(base_render / "mesh_render_contact_sheet.png")),
            ("final inward32 actual 17-view", Image.open(final_render / "mesh_render_contact_sheet.png")),
        ],
        (720, 1280),
        multiview_panel,
    )
    pipeline_panel = output / "mask_checker_flux2_review.png"
    panel(
        [
            ("inward32 mask definition", Image.open(args.mask_review)),
            ("expanded checker input", Image.open(args.checker_sheet)),
            ("Flux2 before / after", Image.open(args.flux_compare)),
        ],
        (640, 1000),
        pipeline_panel,
    )

    cameras = [1, 2, 4, 13, 15, 16]
    tile = (300, 430)
    selected_panel = output / "selected_boundary_views_base_vs_inward32.png"
    canvas = Image.new("RGB", (len(cameras) * tile[0], 2 * tile[1] + 54), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), f"{args.sample_label}: top base / bottom inward32 final", fill=(0, 0, 0))
    for index, cam in enumerate(cameras):
        x = index * tile[0]
        top = fit(Image.open(base_render / "_mesh_rendered" / f"00000_{cam:02d}.png"), tile)
        bottom = fit(Image.open(final_render / "_mesh_rendered" / f"00000_{cam:02d}.png"), tile)
        canvas.paste(top, (x, 28))
        canvas.paste(bottom, (x, 28 + tile[1]))
        draw.text((x + 8, 34), f"cam {cam:02d}", fill=(0, 0, 0))
        draw.text((x + 8, 34 + tile[1]), f"cam {cam:02d}", fill=(0, 0, 0))
    canvas.save(selected_panel)

    summary = {
        "sample": args.sample_label,
        "definition": "checker and consensus invade 32 UV texels into old clean boundary; original clean ears/eyeballs stay hard-locked",
        "core_changed_texels_vs_base": int((diff[core] > 0).sum()),
        "core_max_rgb_diff_vs_base_0_255": int(diff[core].max()) if core.any() else 0,
        "clean_ears_eyes_changed_texels_vs_base": int((diff[clean_ears_eyes] > 0).sum()),
        "clean_ears_eyes_max_rgb_diff_vs_base_0_255": int(diff[clean_ears_eyes].max()) if clean_ears_eyes.any() else 0,
        "released_band_changed_texels_vs_base": int((diff[released] > 0).sum()),
        "released_band_light_residual": {
            "base": light_stats(base, released),
            "final": light_stats(final, released),
        },
        "outputs": {
            "texture_panel": str(texture_panel),
            "front_panel": str(front_panel),
            "multiview_panel": str(multiview_panel),
            "pipeline_panel": str(pipeline_panel),
            "selected_boundary_views": str(selected_panel),
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
