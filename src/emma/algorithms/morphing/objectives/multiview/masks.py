"""Pure mask objectives used by canonical multi-view consistency.

The function bodies in this module preserve the detached optimizer's exact
operation order.  They intentionally depend only on tensors and a namespace
of scalar controls, so they can be qualified without renderer state.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def canonical_mvc_masked_mean(value, mask, eps=1e-8):
    mask = mask.to(device=value.device, dtype=value.dtype)
    return (value * mask).sum() / mask.sum().clamp_min(eps)


def canonical_mvc_alpha_edge_map(alpha):
    alpha = alpha.clamp(0.0, 1.0)
    dx = F.pad(torch.abs(alpha[..., :, 1:] - alpha[..., :, :-1]), (0, 1, 0, 0))
    dy = F.pad(torch.abs(alpha[..., 1:, :] - alpha[..., :-1, :]), (0, 0, 0, 1))
    return (dx + dy).clamp(0.0, 1.0)


def canonical_mvc_mesh_outside_weight(mesh_alpha, alpha_cur, args):
    if mesh_alpha is None or alpha_cur is None:
        return None, None
    mesh_alpha = mesh_alpha.detach().clamp(0.0, 1.0)
    alpha_ref = alpha_cur.detach().clamp(0.0, 1.0)
    outside = (alpha_ref - mesh_alpha).clamp(0.0, 1.0)
    if outside.sum().item() <= 0:
        return None, outside

    outside_space = (1.0 - mesh_alpha).clamp(0.0, 1.0)
    outside_power = float(getattr(args, "canonical_mvc_mesh_outside_power", 1.0))
    if outside_power != 1.0:
        outside_space = outside_space.clamp_min(1e-8).pow(outside_power)

    band = torch.ones_like(mesh_alpha)
    band_k = int(getattr(args, "canonical_mvc_mesh_outside_band_dilate", 0))
    if band_k > 1:
        if band_k % 2 == 0:
            band_k += 1
        dilated = F.max_pool2d(mesh_alpha.unsqueeze(0), kernel_size=band_k, stride=1, padding=band_k // 2).squeeze(0)
        band = (dilated - mesh_alpha).clamp(0.0, 1.0)
        band_floor = float(getattr(args, "canonical_mvc_mesh_outside_band_floor", 0.0))
        if band_floor > 0.0:
            band = (band + band_floor * dilated.clamp(0.0, 1.0)).clamp(0.0, 1.0)

    alpha_power = float(getattr(args, "canonical_mvc_mesh_outside_alpha_power", 1.0))
    weight = outside
    if alpha_power != 1.0:
        weight = weight.clamp_min(1e-8).pow(alpha_power)
    weight = weight * outside_space * band

    smooth_k = int(getattr(args, "canonical_mvc_mesh_outside_smooth", 0))
    if smooth_k > 1:
        if smooth_k % 2 == 0:
            smooth_k += 1
        weight = F.avg_pool2d(weight.unsqueeze(0), kernel_size=smooth_k, stride=1, padding=smooth_k // 2).squeeze(0)
        weight = weight[..., : mesh_alpha.shape[-2], : mesh_alpha.shape[-1]].clamp(0.0, 1.0)
    floor = float(getattr(args, "canonical_mvc_mesh_outside_mask_floor", 0.0))
    if floor > 0.0:
        positive = (weight > 1e-6).to(dtype=weight.dtype)
        weight = (weight + floor * positive).clamp(0.0, 1.0)
    return weight.clamp(0.0, 1.0), outside


__all__ = [
    "canonical_mvc_alpha_edge_map",
    "canonical_mvc_masked_mean",
    "canonical_mvc_mesh_outside_weight",
]
