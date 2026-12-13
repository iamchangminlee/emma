from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Warp depth/normal targets with the same affine used to align the frontal style image."
    )
    p.add_argument("--alignment-summary", required=True, help="summary.json from align_landmarks.py")
    p.add_argument("--depth-map", required=True)
    p.add_argument("--depth-mask", required=True)
    p.add_argument("--normal-map", required=True, help="DSINE normal .npy in HxWx3 [-1,1]")
    p.add_argument("--reference-image", required=True, help="Image whose size defines the warped target size")
    p.add_argument("--output-dir", required=True)
    return p.parse_args()


def load_affine(path: str | Path) -> np.ndarray:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    mat = np.asarray(data["affine_2x3"], dtype=np.float32)
    if mat.shape != (2, 3):
        raise ValueError(f"Expected affine_2x3 shape (2,3), got {mat.shape}")
    return mat


def warp_gray(
    path: str | Path, mat: np.ndarray, size: tuple[int, int], interpolation: int, border: int = 0
) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    return cv2.warpAffine(arr, mat, size, flags=interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = Image.open(args.reference_image).convert("RGB")
    size = ref.size
    mat = load_affine(args.alignment_summary)

    depth = warp_gray(args.depth_map, mat, size, cv2.INTER_LINEAR, border=0)
    mask = warp_gray(args.depth_mask, mat, size, cv2.INTER_NEAREST, border=0)

    normal = np.load(args.normal_map).astype(np.float32)
    if normal.ndim != 3 or normal.shape[-1] != 3:
        raise ValueError(f"Normal map must be HxWx3, got {normal.shape}")
    warped_channels = []
    for c in range(3):
        warped_channels.append(
            cv2.warpAffine(
                normal[..., c], mat, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
            )
        )
    normal_w = np.stack(warped_channels, axis=-1).astype(np.float32)
    valid = mask > 10
    norm = np.linalg.norm(normal_w, axis=-1, keepdims=True)
    normal_w = np.divide(normal_w, np.maximum(norm, 1e-8), out=np.zeros_like(normal_w), where=norm > 1e-8)
    normal_w[~valid] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    Image.fromarray(depth, mode="L").save(out_dir / "depth.png")
    Image.fromarray(mask, mode="L").save(out_dir / "depth_mask.png")
    np.save(out_dir / "dsine_normal.npy", normal_w)


if __name__ == "__main__":
    main()
