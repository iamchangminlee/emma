"""RouteCore spherical-harmonic-rest smooth regularization."""

from __future__ import annotations

import torch


def canonical_mvc_sh_smooth_regularization(gaussians, args):
    weight = float(getattr(args, "canonical_mvc_sh_smooth_weight", 0.0))
    if weight <= 0.0:
        return None
    feats = getattr(gaussians, "_features_rest", None)
    if feats is None or not torch.is_tensor(feats) or feats.numel() == 0:
        return None
    return weight * feats.pow(2).mean()


__all__ = ["canonical_mvc_sh_smooth_regularization"]
