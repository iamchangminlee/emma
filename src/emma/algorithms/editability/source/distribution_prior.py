"""Qualified source distribution-prior publication for compute-map."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from emma.algorithms.editability.source.avatar_geometry import (
    per_face_deviation,
    per_face_residual,
)
from emma.algorithms.editability.source.checkpoint import load_checkpoint_arrays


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


__all__ = ["build_distribution_prior"]
