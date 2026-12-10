"""Qualified spherical-harmonic state control for RouteCore."""

from __future__ import annotations

import torch


@torch.no_grad()
def apply_sh_control_flags(gaussians, args):
    target_degree = int(getattr(args, "force_active_sh_degree", -1))
    if target_degree >= 0:
        max_degree = int(getattr(gaussians, "max_sh_degree", target_degree))
        gaussians.active_sh_degree = max(0, min(target_degree, max_degree))
        print(f"[INFO] Forced active SH degree: {gaussians.active_sh_degree}")
    if getattr(args, "zero_sh_rest_on_start", False):
        feats = getattr(gaussians, "_features_rest", None)
        if feats is not None:
            feats.zero_()
            print("[INFO] Zeroed SH rest features on start")


__all__ = ["apply_sh_control_flags"]
