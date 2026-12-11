#!/usr/bin/env python
"""Convert the dense frontal projection into the protected refit input."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Feather a direct front-view UV projection inward and package it as a textured OBJ."
    )
    parser.add_argument("--source-obj", required=True)
    parser.add_argument("--projection-dir", required=True)
    parser.add_argument("--feather-sigma", type=float, default=2.0)
    return parser.parse_args()


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def save_rgb(array: np.ndarray, path: Path) -> None:
    image = np.clip(array * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(image, mode="RGB").save(path)


def save_gray(array: np.ndarray, path: Path) -> None:
    image = np.clip(array * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(image, mode="L").save(path)


def write_obj_with_texture(source_obj: Path, output_obj: Path, output_mtl: Path, texture_name: str) -> None:
    lines = source_obj.read_text(encoding="utf-8", errors="ignore").splitlines()
    output_lines: list[str] = []
    wrote_mtllib = False
    for line in lines:
        if line.startswith("mtllib "):
            if not wrote_mtllib:
                output_lines.append(f"mtllib {output_mtl.name}")
                wrote_mtllib = True
            continue
        output_lines.append(line)
    if not wrote_mtllib:
        output_lines.insert(0, f"mtllib {output_mtl.name}")
    output_obj.write_text("\n".join(output_lines) + "\n", encoding="utf-8")
    output_mtl.write_text(
        "newmtl Material\n"
        "Ka 1.000000 1.000000 1.000000\n"
        "Kd 1.000000 1.000000 1.000000\n"
        "Ks 0.000000 0.000000 0.000000\n"
        "d 1.0\n"
        "illum 1\n"
        f"map_Kd {texture_name}\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    projection_dir = Path(args.projection_dir)
    source_obj = Path(args.source_obj)

    base_path = projection_dir / "base_texture.png"
    hard_path = projection_dir / "consensus_blended_texture.png"
    coverage_path = projection_dir / "side_observed_vote_mask.png"
    for path in (source_obj, base_path, hard_path, coverage_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    base = load_rgb(base_path)
    hard = load_rgb(hard_path)
    raw_coverage = np.asarray(Image.open(coverage_path).convert("L"), dtype=np.float32) / 255.0
    raw_coverage = (raw_coverage >= 0.5).astype(np.float32)

    # Feather only inward. Unobserved UV texels stay exactly at the B texture.
    blurred = np.asarray(
        Image.fromarray((raw_coverage * 255.0 + 0.5).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(float(args.feather_sigma))
        ),
        dtype=np.float32,
    ) / 255.0
    feather_weight = raw_coverage * blurred
    dense = base * (1.0 - feather_weight[..., None]) + hard * feather_weight[..., None]

    dense_texture_path = projection_dir / "dense_front_projection_texture.png"
    raw_mask_path = projection_dir / "dense_front_coverage_mask.png"
    output_obj = projection_dir / "dense_front_projection_mesh.obj"
    output_mtl = projection_dir / "dense_front_projection_mesh.mtl"

    save_rgb(dense, dense_texture_path)
    save_gray(raw_coverage, raw_mask_path)
    write_obj_with_texture(source_obj, output_obj, output_mtl, dense_texture_path.name)

if __name__ == "__main__":
    main()
