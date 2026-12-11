"""CLI orchestration for source-avatar map assets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from emma.optimization.settings import SOURCE_PRIORS
from emma.algorithms.editability.source.materials import (
    MATERIAL_LABEL_MODE,
    build_material_labels,
    load_checkpoint_arrays,
    per_face_deviation,
    per_face_residual,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build source-avatar material labels and distribution priors from a human 3DGS checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-path", required=True)
    parser.add_argument("--material-dir", required=True)
    parser.add_argument("--distribution-dir", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    material_dir = Path(args.material_dir)
    distribution_dir = Path(args.distribution_dir)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if not Path(args.source_path).exists():
        raise FileNotFoundError(args.source_path)

    summary_path = material_dir / "summary.json"
    material_ready = (
        (material_dir / "gaussian_material_label.npy").exists()
        and (material_dir / "gaussian_fine_flame_label.npy").exists()
        and summary_path.exists()
    )
    if material_ready:
        try:
            material_ready = json.loads(summary_path.read_text(encoding="utf-8")).get("label_mode") == MATERIAL_LABEL_MODE
        except (OSError, json.JSONDecodeError):
            material_ready = False

    distribution_ready = all((distribution_dir / name).is_file() for name in SOURCE_PRIORS.values())
    if args.force or not material_ready:
        print(f"[INFO] Building material labels: {material_dir}")
        build_material_labels(checkpoint, args.source_path, material_dir)
    else:
        print(f"[INFO] Reusing material labels: {material_dir}")
    if args.force or not distribution_ready:
        print(f"[INFO] Building human distribution prior: {distribution_dir}")
        build_distribution_prior(checkpoint, distribution_dir)
    else:
        print(f"[INFO] Reusing human distribution prior: {distribution_dir}")


def build_distribution_prior(checkpoint: Path, distribution_dir: Path) -> None:
    arrays = load_checkpoint_arrays(checkpoint)
    xyz = arrays["xyz"]
    rgb = arrays["rgb"]
    opacity = arrays["opacity"]
    log_scale = arrays["log_scale"]
    log_scale_axes = arrays["log_scale_axes"]
    binding = arrays["binding"]
    xyz_face_residual = per_face_residual(xyz, binding)
    color_dev = per_face_deviation(rgb, binding)
    luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    saturation = (rgb.max(1) - rgb.min(1)).clip(0.0, 1.0)
    bright_low_op = (luma * (1.0 - opacity)).clip(0.0, 1.0)
    gray_low_op = ((1.0 - saturation) * luma * (1.0 - opacity)).clip(0.0, 1.0)

    finite = np.isfinite(color_dev) & np.isfinite(opacity) & np.isfinite(log_scale)
    priors = {
        "weight": finite,
        "color_dev": color_dev,
        "opacity": opacity,
        "log_scale": log_scale,
        "log_scale_axes": log_scale_axes,
        "xyz_face_residual": xyz_face_residual,
        "bright_low_op": bright_low_op,
        "gray_low_op": gray_low_op,
    }
    distribution_dir.mkdir(parents=True, exist_ok=True)
    for name, filename in SOURCE_PRIORS.items():
        np.save(distribution_dir / filename, priors[name].astype(np.float32))


if __name__ == "__main__":
    main()
