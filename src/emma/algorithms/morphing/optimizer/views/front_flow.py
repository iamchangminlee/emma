"""Qualified canonical-MVC front-flow score loading for RouteCore."""

from __future__ import annotations

import os

import numpy as np
import torch


def canonical_mvc_load_front_flow_face_scores(gaussians, args):
    path = str(getattr(args, "canonical_mvc_front_flow_score_path", "") or "")
    if not path:
        return None
    if not os.path.exists(path):
        print(f"[WARN] Front flow score path does not exist: {path}")
        return None
    scores = torch.from_numpy(np.load(path)).float()
    n_faces = int(gaussians.faces.shape[0]) if getattr(gaussians, "faces", None) is not None else int(scores.numel())
    if scores.numel() != n_faces:
        print(f"[WARN] Front flow score length mismatch: got {scores.numel()}, expected {n_faces}")
        return None
    q = float(getattr(args, "canonical_mvc_front_flow_normalize_q", 0.98))
    qv = torch.quantile(scores, max(0.0, min(1.0, q))).clamp_min(1e-8)
    scores = (scores / qv).clamp(0.0, 1.0)
    power = float(getattr(args, "canonical_mvc_front_flow_power", 1.0))
    if power != 1.0:
        scores = scores.clamp_min(1e-8).pow(power)
    print(
        "[INFO] Loaded front deformation-flow scores: "
        f"path={path}, q={q:.3f}, min/mean/max="
        f"{scores.min().item():.4f}/{scores.mean().item():.4f}/{scores.max().item():.4f}"
    )
    return scores


__all__ = ["canonical_mvc_load_front_flow_face_scores"]
