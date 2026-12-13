from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def parse_args():
    ap = argparse.ArgumentParser(
        description="Align a white-bg frontal style image to a target mesh alpha by scale+translation search."
    )
    ap.add_argument("--source-image", required=True)
    ap.add_argument("--mesh-alpha", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--output-name", default="front_aligned.png")
    ap.add_argument("--scale-min", type=float, default=0.90)
    ap.add_argument("--scale-max", type=float, default=1.10)
    ap.add_argument("--scale-step", type=float, default=0.005)
    ap.add_argument("--dx-range", type=int, default=36)
    ap.add_argument("--dy-range", type=int, default=36)
    ap.add_argument("--coarse-step", type=int, default=2)
    ap.add_argument("--fg-threshold", type=float, default=0.18)
    ap.add_argument("--search-width", type=int, default=220)
    return ap.parse_args()


def foreground_mask(img: Image.Image, th: float):
    arr = np.asarray(img.convert("RGB")).astype(np.float32) / 255.0
    white_dist = np.linalg.norm(1.0 - arr, axis=2) / np.sqrt(3.0)
    soft = np.clip((white_dist - 0.025) / 0.12, 0, 1)
    return soft > th


def paste_scaled(src: Image.Image, scale: float, dx: int, dy: int, size):
    W, H = size
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    sw = max(1, int(round(W * scale)))
    sh = max(1, int(round(H * scale)))
    im = src.resize((sw, sh), Image.Resampling.LANCZOS)
    x = (W - sw) // 2 + dx
    y = (H - sh) // 2 + dy
    canvas.paste(im, (x, y))
    return canvas


def largest_component(mask):
    labels, count = ndimage.label(mask)
    if count <= 1:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def score(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    extra = np.logical_and(a, ~b).sum()
    missing = np.logical_and(b, ~a).sum()
    # Penalize asymmetric excess a little so ears don't look good by simply expanding all fg.
    iou = float(inter / max(union, 1))
    return (
        iou - 0.03 * float(extra / max(a.sum(), 1)) - 0.03 * float(missing / max(b.sum(), 1)),
        iou,
        int(extra),
        int(missing),
    )


def search(source, reference, scales, threshold, *, coarse=None, best=None):
    """Refine around the running best translation at each scale, preserving tie order."""
    mask = largest_component(np.asarray(reference, np.float32) / 255.0 > threshold)
    for scale in scales:
        if coarse is None:
            shifts_y = range(best["dy"] - 3, best["dy"] + 4)
        else:
            shifts_y = coarse[1]
        for dy in shifts_y:
            shifts_x = range(best["dx"] - 3, best["dx"] + 4) if coarse is None else coarse[0]
            for dx in shifts_x:
                image = paste_scaled(source, float(scale), dx, dy, reference.size)
                candidate = largest_component(foreground_mask(image, threshold))
                value, iou, extra, missing = score(candidate, mask)
                if best is None or value > best["score"]:
                    best = dict(score=value, iou=iou, extra=extra, missing=missing, scale=float(scale), dx=dx, dy=dy)
    return best


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    src_full = Image.open(args.source_image).convert("RGB")
    mesh_full = Image.open(args.mesh_alpha).convert("L")
    full_size = mesh_full.size
    src_full = src_full.resize(full_size, Image.Resampling.LANCZOS)
    factor = max(1, int(round(full_size[0] / max(1, args.search_width))))
    search_size = (max(1, full_size[0] // factor), max(1, full_size[1] // factor))
    src = src_full.resize(search_size, Image.Resampling.LANCZOS)
    mesh_img = mesh_full.resize(search_size, Image.Resampling.BILINEAR)
    dx = max(1, round(args.dx_range / factor))
    dy = max(1, round(args.dy_range / factor))
    step = max(1, round(args.coarse_step / factor))
    coarse = (range(-dx, dx + 1, step), range(-dy, dy + 1, step))
    scales = np.arange(args.scale_min, args.scale_max + 1e-9, args.scale_step)
    best = search(src, mesh_img, scales, args.fg_threshold, coarse=coarse)

    # Refine first at search resolution, then repeat in the original pixel coordinates.
    for level, (image, reference) in enumerate(((src, mesh_img), (src_full, mesh_full))):
        scales = np.arange(best["scale"] - args.scale_step, best["scale"] + args.scale_step + 1e-9, args.scale_step / 5)
        if level == 1:
            best = dict(dx=round(best["dx"] * factor), dy=round(best["dy"] * factor), score=-1e9)
        best = search(image, reference, scales, args.fg_threshold, best=best)

    aligned = paste_scaled(src_full, best["scale"], best["dx"], best["dy"], full_size)
    aligned.save(out / args.output_name)
    (out / "summary.json").write_text(json.dumps({"best": best}, indent=2))


if __name__ == "__main__":
    main()
