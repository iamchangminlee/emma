"""Align spatial supervision and measure silhouette errors."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_mean(value, mask, eps=1e-8):
    """Empty masks contribute zero without a device-to-host check."""
    return (value * mask).sum() / mask.sum().clamp_min(eps)


def alpha_edge(alpha):
    alpha = alpha.clamp(0.0, 1.0)
    dx = F.pad(torch.abs(alpha[..., :, 1:] - alpha[..., :, :-1]), (0, 1, 0, 0))
    dy = F.pad(torch.abs(alpha[..., 1:, :] - alpha[..., :-1, :]), (0, 0, 0, 1))
    return (dx + dy).clamp(0.0, 1.0)


def resize_to_view(image, size):
    if image.shape[-2:] == size:
        return image
    return F.interpolate(image.unsqueeze(0), size=size, mode="bilinear", align_corners=False).squeeze(0)
