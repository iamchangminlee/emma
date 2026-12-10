"""Qualified canonical-MVC Gaussian mask loading boundary v1."""

from __future__ import annotations

import os

import numpy as np
import torch


def canonical_mvc_load_gaussian_mask_scores(path, gaussians, label, pad_value=1.0):
    path = str(path or "")
    if not path:
        return None
    if not os.path.exists(path):
        print(f"[WARN] {label} path does not exist: {path}")
        return None
    scores = torch.from_numpy(np.load(path)).float().flatten()
    n_gauss = int(gaussians.get_xyz.shape[0])
    if scores.numel() != n_gauss:
        raise RuntimeError(
            f"{label} cardinality mismatch: {path} has N={scores.numel()}, expected N={n_gauss}; production masks are never padded or truncated"
        )
    scores = scores.clamp(0.0, 1.0)
    print(
        f"[INFO] Loaded {label}: path={path}, values={scores.numel()}, "
        f"mean={scores.mean().item():.4f}, max={scores.max().item():.4f}"
    )
    return scores


__all__ = ["canonical_mvc_load_gaussian_mask_scores"]
