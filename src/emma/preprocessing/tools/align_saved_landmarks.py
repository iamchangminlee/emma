from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from emma.preprocessing.tools.align_landmarks import (
    anchors_from_points,
    detect_star68_points,
    estimate_similarity,
    save_alignment,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Align a front using saved VHAP source landmarks and STAR target landmarks."
    )
    p.add_argument("--source-image", required=True)
    p.add_argument("--source-landmarks", required=True)
    p.add_argument("--source-landmark-reference-image", required=True)
    p.add_argument("--source-prealign-summary", required=True)
    p.add_argument("--target-image", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--output-name", default="front_lmk_aligned_to_ga_mesh.png")
    p.add_argument("--max-mean-error", type=float, default=15.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    source = Image.open(args.source_image).convert("RGB")
    target = Image.open(args.target_image).convert("RGB")
    source = source.resize(target.size, Image.Resampling.LANCZOS)
    ref_w, ref_h = Image.open(args.source_landmark_reference_image).size
    out_w, out_h = source.size

    saved = np.load(args.source_landmarks)["face_landmark_2d"]
    if saved.ndim == 3:
        saved = saved[0]
    source_points = np.asarray(saved[:68, :2], dtype=np.float32)
    if float(np.nanmax(np.abs(source_points))) <= 2.0:
        source_points *= np.asarray([ref_w, ref_h], dtype=np.float32)

    prealign = json.loads(Path(args.source_prealign_summary).read_text(encoding="utf-8"))["best"]
    scale = float(prealign["scale"])
    dx, dy = float(prealign["dx"]), float(prealign["dy"])
    source_points[:, 0] *= out_w / float(ref_w)
    source_points[:, 1] *= out_h / float(ref_h)
    scaled_w, scaled_h = int(round(out_w * scale)), int(round(out_h * scale))
    source_points[:, 0] = source_points[:, 0] * scaled_w / out_w + (out_w - scaled_w) // 2 + dx
    source_points[:, 1] = source_points[:, 1] * scaled_h / out_h + (out_h - scaled_h) // 2 + dy

    target_points = detect_star68_points(target)
    source_anchors = anchors_from_points(source_points)
    target_anchors = anchors_from_points(target_points)
    affine = estimate_similarity(source_anchors, target_anchors)
    aligned_anchors = (
        np.concatenate([source_anchors, np.ones((len(source_anchors), 1), dtype=np.float32)], axis=1) @ affine.T
    )
    mean_error = float(np.linalg.norm(aligned_anchors - target_anchors, axis=1).mean())
    final_scale = float(affine[0, 0])
    if not 0.75 <= final_scale <= 1.25 or not 0 <= mean_error <= args.max_mean_error:
        raise RuntimeError(f"unsafe fallback affine: scale={final_scale:.6f}, mean_error={mean_error:.3f}px")

    save_alignment(source, affine, Path(args.output_dir) / args.output_name)


if __name__ == "__main__":
    main()
