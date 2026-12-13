from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Align a frontal style image to a mesh-rendered front image using face landmarks."
    )
    p.add_argument("--source-image", required=True, help="Stylized/no-cloth frontal image to transform.")
    p.add_argument(
        "--target-image", required=True, help="Mesh+texture frontal render in the desired GA coordinate."
    )
    p.add_argument("--output-dir", required=True)
    p.add_argument("--output-name", default="front_lmk_aligned.png")
    return p.parse_args()


def detect_star68_points(img: Image.Image) -> np.ndarray:
    from vhap.util.landmark_detector_star import LandmarkDetectorSTAR

    arr = np.asarray(img.convert("RGB"))
    detector = LandmarkDetectorSTAR()
    _bbox, lmks = detector.detect_single_image(arr)
    if lmks.shape[0] < 68 or np.all(lmks[:, 2] <= 0):
        raise RuntimeError("STAR/dlib failed to detect 68 face landmarks")
    h, w = arr.shape[:2]
    pts = lmks[:, :2].astype(np.float32).copy()
    pts[:, 0] *= w
    pts[:, 1] *= h
    return pts


# Use interior features. The stylized jawline and hairline can differ substantially.
STAR68_ANCHOR_GROUPS: dict[str, list[int]] = {
    "left_eye": [36, 37, 38, 39, 40, 41],
    "right_eye": [42, 43, 44, 45, 46, 47],
    "nose": [27, 28, 29, 30, 31, 32, 33, 34, 35],
    "mouth": [48, 54, 62, 66],
    "mid_face": [30, 33, 51, 57],
}


def anchors_from_points(points: np.ndarray) -> np.ndarray:
    anchors = [points[indices].mean(axis=0) for indices in STAR68_ANCHOR_GROUPS.values()]
    return np.asarray(anchors, dtype=np.float32)


def estimate_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Fit a uniform scale and translation, with no in-plane rotation."""
    src_c = src.mean(axis=0)
    dst_c = dst.mean(axis=0)
    src0 = src - src_c
    dst0 = dst - dst_c
    denom = float((src0 * src0).sum())
    scale = 1.0 if denom < 1e-8 else float((src0 * dst0).sum() / denom)
    trans = dst_c - scale * src_c
    return np.array([[scale, 0.0, trans[0]], [0.0, scale, trans[1]]], dtype=np.float32)


def save_alignment(source: Image.Image, affine: np.ndarray, output: Path) -> None:
    """Apply the portrait transform and pass the same matrix to the depth and normal warp."""
    if not np.isfinite(affine).all():
        raise ValueError("non-finite landmark transform")
    aligned = cv2.warpAffine(
        np.asarray(source), affine, source.size, flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(aligned).save(output)
    summary = {"affine_2x3": affine.tolist()}
    (output.parent / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    target = Image.open(args.target_image).convert("RGB")
    source = Image.open(args.source_image).convert("RGB").resize(target.size, Image.Resampling.LANCZOS)
    src = anchors_from_points(detect_star68_points(source))
    dst = anchors_from_points(detect_star68_points(target))
    save_alignment(source, estimate_similarity(src, dst), Path(args.output_dir) / args.output_name)


if __name__ == "__main__":
    main()
