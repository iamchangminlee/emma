"""Native RouteCore canonical-MVC front-focus-mask construction."""

from __future__ import annotations

import torch.nn.functional as F


def canonical_mvc_target_foreground(gt, args):
    gt = gt.clamp(0.0, 1.0)
    signal = (1.0 - gt).amax(dim=0, keepdim=True)
    threshold = float(getattr(args, "canonical_mvc_front_focus_fg_threshold", 0.03))
    softness = max(float(getattr(args, "canonical_mvc_front_focus_fg_softness", 0.05)), 1e-6)
    fg = ((signal - threshold) / softness).clamp(0.0, 1.0)
    k = int(getattr(args, "canonical_mvc_front_focus_fg_dilate", 0))
    if k > 1:
        fg = F.max_pool2d(fg.unsqueeze(0), kernel_size=k, stride=1, padding=k // 2).squeeze(0)
        fg = fg[..., : gt.shape[-2], : gt.shape[-1]].clamp(0.0, 1.0)
    return fg


def canonical_mvc_build_front_focus_mask(gt, alpha, flow_map, args):
    if flow_map is None:
        return None
    fg = canonical_mvc_target_foreground(gt, args).to(device=flow_map.device, dtype=flow_map.dtype)
    alpha_t = alpha.to(device=flow_map.device, dtype=flow_map.dtype).clamp(0.0, 1.0)
    k = int(getattr(args, "canonical_mvc_front_focus_prior_alpha_dilate", 0))
    if k > 1:
        alpha_t = F.max_pool2d(alpha_t.unsqueeze(0), kernel_size=k, stride=1, padding=k // 2).squeeze(0)
        alpha_t = alpha_t[..., : flow_map.shape[-2], : flow_map.shape[-1]].clamp(0.0, 1.0)
    gap = (fg - alpha_t).clamp(0.0, 1.0)
    gap_weight = float(getattr(args, "canonical_mvc_front_focus_gap_boost", 1.0))
    focus = (flow_map.clamp(0.0, 1.0) * fg * (1.0 + gap_weight * gap)).clamp(0.0, 1.0)
    floor = float(getattr(args, "canonical_mvc_front_focus_floor", 0.0))
    if floor > 0.0:
        focus = (floor + (1.0 - floor) * focus).clamp(0.0, 1.0)
    return focus


__all__ = [
    "canonical_mvc_build_front_focus_mask",
    "canonical_mvc_target_foreground",
]
