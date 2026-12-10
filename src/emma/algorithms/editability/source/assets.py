"""Qualified CLI orchestration for source-avatar map assets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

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

    distribution_ready = all((distribution_dir / name).exists() for name in (
        "source_distribution_weight.npy",
        "source_opacity.npy",
        "source_log_scale_axes.npy",
        "source_xyz_face_residual.npy",
    ))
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


def build_distribution_prior(checkpoint: Path, distribution_dir: Path) -> dict:
    arrays = load_checkpoint_arrays(checkpoint)
    xyz = arrays["xyz"]
    rgb = arrays["rgb"]
    opacity = arrays["opacity"]
    log_scale = arrays["log_scale"]
    log_scale_axes = arrays["log_scale_axes"]
    binding = arrays["binding"]
    xyz_face_residual = per_face_residual(xyz, binding)
    color_dev = per_face_deviation(rgb, binding)
    opacity_dev = per_face_deviation(opacity, binding)
    scale_dev = per_face_deviation(log_scale, binding)
    luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    saturation = (rgb.max(1) - rgb.min(1)).clip(0.0, 1.0)
    bright_low_op = (luma * (1.0 - opacity)).clip(0.0, 1.0)
    gray_low_op = ((1.0 - saturation) * luma * (1.0 - opacity)).clip(0.0, 1.0)

    finite = np.isfinite(color_dev) & np.isfinite(opacity) & np.isfinite(log_scale)
    base_w = finite.astype(np.float32)
    color_w = base_w.copy()
    opacity_w = base_w.copy()
    scale_w = base_w.copy()
    risk_w = base_w.copy()

    distribution_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_rgb.npy": rgb.astype(np.float32),
        "source_opacity.npy": opacity.astype(np.float32),
        "source_log_scale.npy": log_scale.astype(np.float32),
        "source_log_scale_axes.npy": log_scale_axes.astype(np.float32),
        "source_xyz_face_residual.npy": xyz_face_residual.astype(np.float32),
        "source_color_dev.npy": color_dev.astype(np.float32),
        "source_opacity_dev.npy": opacity_dev.astype(np.float32),
        "source_scale_dev.npy": scale_dev.astype(np.float32),
        "source_bright_low_op_risk.npy": bright_low_op.astype(np.float32),
        "source_gray_low_op_risk.npy": gray_low_op.astype(np.float32),
        "source_distribution_weight.npy": base_w.astype(np.float32),
        "source_distribution_color_weight.npy": color_w.astype(np.float32),
        "source_distribution_opacity_weight.npy": opacity_w.astype(np.float32),
        "source_distribution_scale_weight.npy": scale_w.astype(np.float32),
        "source_distribution_risk_weight.npy": risk_w.astype(np.float32),
    }
    for name, arr in payload.items():
        np.save(distribution_dir / name, arr)
    summary = {
        "human_checkpoint": str(checkpoint),
        "n_source": int(rgb.shape[0]),
        "stats": {
            "opacity_mean": float(opacity.mean()),
            "log_scale_mean": float(log_scale.mean()),
            "xyz_face_residual_mean": float(np.linalg.norm(xyz_face_residual, axis=1).mean()),
            "color_dev_mean": float(color_dev.mean()),
            "color_dev_p99": float(np.percentile(color_dev, 99)),
            "gray_low_op_mean": float(gray_low_op.mean()),
            "weight_mean": float(base_w.mean()),
        },
        "files": {name: str(distribution_dir / name) for name in payload},
    }
    (distribution_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
