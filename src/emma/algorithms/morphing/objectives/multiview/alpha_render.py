"""Qualified canonical-MVC Gaussian alpha rendering."""

from __future__ import annotations

import torch

from emma.algorithms.morphing.objectives.multiview.projection import (
    render_precomputed_color_tensor,
)


def render_gaussian_alpha_map(gaussians, cam, pipe):
    colors = torch.ones((gaussians.get_xyz.shape[0], 3), device=gaussians.get_xyz.device, dtype=gaussians.get_xyz.dtype)
    black = torch.zeros((3,), device=gaussians.get_xyz.device, dtype=gaussians.get_xyz.dtype)
    alpha_rgb = render_precomputed_color_tensor(gaussians, cam, colors, black, pipe).clamp(0.0, 1.0)
    return alpha_rgb.mean(dim=0, keepdim=True).clamp(0.0, 1.0)


__all__ = ["render_gaussian_alpha_map"]
