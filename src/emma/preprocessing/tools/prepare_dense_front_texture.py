"""Convert the dense frontal projection into the protected refit input."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from emma.preprocessing.context import TargetPreprocessContext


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


def prepare_dense_front(context: TargetPreprocessContext) -> None:
    """Feather only the observed texels, leaving the base texture outside them."""
    paths = context.paths
    base_path, hard_path, coverage_path = paths.projected_front
    base = load_rgb(base_path)
    hard = load_rgb(hard_path)
    raw_coverage = np.asarray(Image.open(coverage_path).convert("L"), dtype=np.float32) / 255.0
    raw_coverage = (raw_coverage >= 0.5).astype(np.float32)

    blurred = np.asarray(
        Image.fromarray((raw_coverage * 255.0 + 0.5).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(context.recipe.dense_front_feather_sigma)
        ),
        dtype=np.float32,
    ) / 255.0
    feather_weight = raw_coverage * blurred
    dense = base * (1.0 - feather_weight[..., None]) + hard * feather_weight[..., None]

    save_rgb(dense, paths.dense_front_texture)
    save_gray(raw_coverage, paths.front_projection_coverage)
    write_obj_with_texture(
        paths.initial_mesh, paths.dense_front_mesh, paths.dense_front_mesh.with_suffix(".mtl"),
        paths.dense_front_texture.name,
    )
