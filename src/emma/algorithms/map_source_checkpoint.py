"""Qualified checkpoint decoder for the source-avatar map stage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def load_checkpoint_arrays(path: Path) -> dict[str, np.ndarray]:
    params, iteration = torch.load(str(path), map_location="cpu")
    xyz = params[1].detach().float().cpu().numpy().astype(np.float32)
    fdc = params[2]
    sh = fdc[:, 0, :] if fdc.ndim == 3 else fdc
    rgb = SH2RGB(sh).detach().float().cpu().numpy().clip(0.0, 1.0).astype(np.float32)
    opacity = torch.sigmoid(params[6]).detach().float().view(-1).cpu().numpy().clip(0.0, 1.0).astype(np.float32)
    log_scale_axes = params[4].detach().float().cpu().numpy().astype(np.float32)
    log_scale = log_scale_axes.mean(axis=1).astype(np.float32)
    binding = params[7].detach().long().cpu().numpy().astype(np.int64)
    arrays = {
        "iteration": int(iteration),
        "xyz": xyz,
        "rgb": rgb,
        "opacity": opacity,
        "log_scale": log_scale,
        "log_scale_axes": log_scale_axes,
        "binding": binding,
    }
    cardinalities = {
        name: int(value.shape[0])
        for name, value in arrays.items()
        if isinstance(value, np.ndarray)
    }
    if len(set(cardinalities.values())) != 1:
        raise RuntimeError(
            f"Checkpoint Gaussian cardinality mismatch for {path}: {cardinalities}"
        )
    return arrays


__all__ = ["load_checkpoint_arrays"]
