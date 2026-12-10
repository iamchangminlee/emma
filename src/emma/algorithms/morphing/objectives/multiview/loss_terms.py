"""Qualified tensor primitives for the canonical-MVC monitor objective."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from emma.algorithms.morphing.objectives.multiview.masks import (
    canonical_mvc_alpha_edge_map,
    canonical_mvc_masked_mean,
)
from emma.algorithms.morphing.objectives.multiview.tensor_ops import canonical_mvc_lowpass


def masked_ssim_inputs(pred, gt, keep_mask):
    if keep_mask is None:
        return pred, gt
    if keep_mask.shape[-2:] != pred.shape[-2:]:
        keep_mask = F.interpolate(
            keep_mask.unsqueeze(0),
            size=pred.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    keep_mask = keep_mask.to(device=pred.device, dtype=pred.dtype).clamp(0.0, 1.0)
    pred_masked = pred * keep_mask + gt.detach() * (1.0 - keep_mask)
    return pred_masked, gt


def canonical_mvc_prepare_depth(depth, target_hw, device, dtype):
    if depth is None:
        return None, None
    depth = depth.to(device=device, dtype=dtype)
    if depth.dim() == 2:
        depth = depth.unsqueeze(0)
    elif depth.dim() == 3 and depth.shape[0] != 1:
        depth = depth[:1]
    elif depth.dim() == 4:
        depth = depth[0, :1]
    if depth.shape[-2:] != target_hw:
        finite = torch.isfinite(depth).to(dtype=dtype)
        safe = torch.where(torch.isfinite(depth), depth, torch.zeros_like(depth))
        safe = F.interpolate(safe.unsqueeze(0), size=target_hw, mode="nearest").squeeze(0)
        finite = F.interpolate(finite.unsqueeze(0), size=target_hw, mode="nearest").squeeze(0) > 0.5
        return safe, finite.to(dtype=dtype)
    finite = torch.isfinite(depth)
    depth = torch.where(finite, depth, torch.zeros_like(depth))
    return depth, finite.to(dtype=dtype)


def canonical_mvc_depth_to_normal(depth, valid_mask=None):
    if depth is None:
        return None
    if depth.dim() == 2:
        depth = depth.unsqueeze(0)
    depth = depth[:1]
    d = torch.where(torch.isfinite(depth), depth, torch.zeros_like(depth))
    padded = F.pad(d.unsqueeze(0), (1, 1, 1, 1), mode="replicate").squeeze(0)
    dzdx = 0.5 * (padded[:, 1:-1, 2:] - padded[:, 1:-1, :-2])
    dzdy = 0.5 * (padded[:, 2:, 1:-1] - padded[:, :-2, 1:-1])
    normal = torch.cat([-dzdx, -dzdy, torch.ones_like(d)], dim=0)
    normal = F.normalize(normal, dim=0, eps=1e-6)
    if valid_mask is not None:
        if valid_mask.dim() == 2:
            valid_mask = valid_mask.unsqueeze(0)
        normal = normal * valid_mask[:1].to(device=normal.device, dtype=normal.dtype)
    return normal.clamp(-1.0, 1.0)


def canonical_mvc_deform_boundary_weight(mesh_alpha, deform_map, args):
    if mesh_alpha is None or deform_map is None:
        return None
    edge = canonical_mvc_alpha_edge_map(mesh_alpha)
    flow = deform_map.to(device=edge.device, dtype=edge.dtype).clamp(0.0, 1.0)
    if flow.shape[-2:] != edge.shape[-2:]:
        flow = F.interpolate(flow.unsqueeze(0), size=edge.shape[-2:], mode="bilinear", align_corners=False).squeeze(0)
    power = float(getattr(args, "canonical_mvc_deform_boundary_flow_power", 1.0))
    if power != 1.0:
        flow = flow.clamp_min(1e-8).pow(power)
    weight = (edge * flow).clamp(0.0, 1.0)
    dilate_k = int(getattr(args, "canonical_mvc_deform_boundary_dilate", 0))
    if dilate_k > 1:
        if dilate_k % 2 == 0:
            dilate_k += 1
        weight = F.max_pool2d(weight.unsqueeze(0), kernel_size=dilate_k, stride=1, padding=dilate_k // 2).squeeze(0)
    smooth_k = int(getattr(args, "canonical_mvc_deform_boundary_smooth", 0))
    if smooth_k > 1:
        weight = canonical_mvc_lowpass(weight, smooth_k)
    return weight.clamp(0.0, 1.0)


def canonical_mvc_weighted_alpha_tv(alpha, weight):
    if weight is None or weight.sum().item() <= 0:
        return None
    dx = torch.abs(alpha[..., :, 1:] - alpha[..., :, :-1])
    wx = 0.5 * (weight[..., :, 1:] + weight[..., :, :-1])
    dy = torch.abs(alpha[..., 1:, :] - alpha[..., :-1, :])
    wy = 0.5 * (weight[..., 1:, :] + weight[..., :-1, :])
    denom = (wx.sum() + wy.sum()).clamp_min(1e-8)
    return ((dx * wx).sum() + (dy * wy).sum()) / denom


def canonical_mvc_mesh_deficit_weight(mesh_alpha, alpha_cur, trust, deform_map, args):
    if mesh_alpha is None or alpha_cur is None:
        return None, None
    mesh_alpha = mesh_alpha.clamp(0.0, 1.0).detach()
    alpha_ref = alpha_cur.detach().clamp(0.0, 1.0)
    deficit = (mesh_alpha - alpha_ref).clamp(0.0, 1.0)
    if deficit.sum().item() <= 0:
        return None, deficit

    weight = deficit
    if trust is not None:
        weight = weight * trust.detach().clamp(0.0, 1.0)
    if deform_map is not None:
        flow = deform_map.to(device=weight.device, dtype=weight.dtype).clamp(0.0, 1.0)
        if flow.shape[-2:] != weight.shape[-2:]:
            flow = F.interpolate(flow.unsqueeze(0), size=weight.shape[-2:], mode="bilinear", align_corners=False).squeeze(0)
        flow_power = float(getattr(args, "canonical_mvc_mesh_deficit_flow_power", 1.0))
        if flow_power != 1.0:
            flow = flow.clamp_min(1e-8).pow(flow_power)
        flow_floor = float(getattr(args, "canonical_mvc_mesh_deficit_flow_floor", 0.0))
        if flow_floor > 0.0:
            flow = (flow_floor + (1.0 - flow_floor) * flow).clamp(0.0, 1.0)
        weight = weight * flow

    power = float(getattr(args, "canonical_mvc_mesh_deficit_mask_power", 1.0))
    if power != 1.0:
        weight = weight.clamp_min(1e-8).pow(power)

    dilate_k = int(getattr(args, "canonical_mvc_mesh_deficit_dilate", 0))
    if dilate_k > 1:
        if dilate_k % 2 == 0:
            dilate_k += 1
        weight = F.max_pool2d(weight.unsqueeze(0), kernel_size=dilate_k, stride=1, padding=dilate_k // 2).squeeze(0)
    smooth_k = int(getattr(args, "canonical_mvc_mesh_deficit_smooth", 0))
    if smooth_k > 1:
        weight = canonical_mvc_lowpass(weight, smooth_k)
    floor = float(getattr(args, "canonical_mvc_mesh_deficit_mask_floor", 0.0))
    if floor > 0.0:
        positive = (weight > 1e-6).to(dtype=weight.dtype)
        weight = (weight + floor * positive).clamp(0.0, 1.0)
    return weight.clamp(0.0, 1.0), deficit


def canonical_mvc_mesh_alpha_fill_loss(mesh_alpha, alpha_cur, args):
    if mesh_alpha is None or alpha_cur is None:
        return None, None
    mesh_alpha = mesh_alpha.detach().clamp(0.0, 1.0)
    alpha_cur = alpha_cur.clamp(0.0, 1.0)
    threshold = float(getattr(args, "canonical_mvc_mesh_alpha_fill_mask_threshold", 0.25))
    softness = max(float(getattr(args, "canonical_mvc_mesh_alpha_fill_mask_softness", 0.20)), 1e-6)
    mask = ((mesh_alpha - threshold) / softness).clamp(0.0, 1.0)
    power = float(getattr(args, "canonical_mvc_mesh_alpha_fill_mask_power", 1.0))
    if power != 1.0:
        mask = mask.clamp_min(1e-8).pow(power)
    k = int(getattr(args, "canonical_mvc_mesh_alpha_fill_dilate", 0))
    if k > 1:
        if k % 2 == 0:
            k += 1
        mask = F.max_pool2d(mask.unsqueeze(0), kernel_size=k, stride=1, padding=k // 2).squeeze(0)
        mask = mask[..., : alpha_cur.shape[-2], : alpha_cur.shape[-1]].clamp(0.0, 1.0)
    k = int(getattr(args, "canonical_mvc_mesh_alpha_fill_smooth", 0))
    if k > 1:
        if k % 2 == 0:
            k += 1
        mask = F.avg_pool2d(mask.unsqueeze(0), kernel_size=k, stride=1, padding=k // 2).squeeze(0)
        mask = mask[..., : alpha_cur.shape[-2], : alpha_cur.shape[-1]].clamp(0.0, 1.0)
    floor = float(getattr(args, "canonical_mvc_mesh_alpha_fill_mask_floor", 0.0))
    if floor > 0.0:
        positive = (mask > 1e-6).to(dtype=mask.dtype)
        mask = (mask + floor * positive).clamp(0.0, 1.0)
    if mask.sum().item() <= 0:
        return None, mask
    alpha_floor = float(getattr(args, "canonical_mvc_mesh_alpha_fill_floor", 0.98))
    alpha_gap = (alpha_floor - alpha_cur).clamp_min(0.0) / max(alpha_floor, 1e-6)
    return canonical_mvc_masked_mean(alpha_gap, mask), mask


def _canonical_mvc_report_scalar(value, defer_to_iteration_end=False):
    """Keep metric-only CUDA scalars asynchronous until the view loop is done."""
    if not torch.is_tensor(value):
        return float(value)
    value = value.detach()
    if defer_to_iteration_end:
        return value
    return float(value.item())


def _materialize_deferred_scalar_lists(stat_lists):
    """Convert all deferred scalar metrics with one device-to-host synchronization."""
    pending = []
    destinations = []
    for values in stat_lists:
        for index, value in enumerate(values):
            if torch.is_tensor(value):
                if value.numel() != 1:
                    raise ValueError("Deferred monitor statistics must be scalar tensors")
                pending.append(value.detach().reshape(()))
                destinations.append((values, index))
    if not pending:
        return
    realized = torch.stack(pending).cpu().tolist()
    for (values, index), value in zip(destinations, realized):
        values[index] = float(value)


__all__ = [
    "_canonical_mvc_report_scalar",
    "_materialize_deferred_scalar_lists",
    "canonical_mvc_deform_boundary_weight",
    "canonical_mvc_depth_to_normal",
    "canonical_mvc_mesh_alpha_fill_loss",
    "canonical_mvc_mesh_deficit_weight",
    "canonical_mvc_prepare_depth",
    "canonical_mvc_weighted_alpha_tv",
    "masked_ssim_inputs",
]
