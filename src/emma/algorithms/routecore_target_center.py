"""Qualified target-center primitive used by RouteCore camera setup."""

from __future__ import annotations

import torch


@torch.no_grad()
def get_target_center(gaussians):
    if hasattr(gaussians, "verts") and gaussians.verts is not None:
        v = gaussians.verts[0] if gaussians.verts.dim() == 3 else gaussians.verts
        return v.mean(dim=0).detach()
    return gaussians.get_xyz.mean(dim=0).detach()


__all__ = ["get_target_center"]
