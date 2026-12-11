"""Confidence-weighted photometric objectives used by Optimizer.

These functions are deliberately free of optimizer and renderer state.  They
preserve the historical operation order so both the forward scalar and the
gradient with respect to the rendered image remain reproducible.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from emma.external.gaussian_avatar import gaussian_avatar_module


def _aligned_confidence(
    confidence: torch.Tensor, prediction: torch.Tensor
) -> torch.Tensor:
    if confidence.shape[-2:] != prediction.shape[-2:]:
        confidence = F.interpolate(
            confidence.unsqueeze(0),
            size=prediction.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    return confidence.to(device=prediction.device, dtype=prediction.dtype)


def weighted_l1_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    confidence: torch.Tensor,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """Mean absolute RGB error normalized by confidence mass."""

    confidence = _aligned_confidence(confidence, prediction)
    error = torch.abs(prediction - target)
    return (error * confidence).sum() / (
        confidence.sum() * prediction.shape[0] + eps
    )


def weighted_image_gradient_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    confidence: torch.Tensor,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """Match local RGB transitions without introducing mask-boundary edges."""

    confidence = _aligned_confidence(confidence, prediction)
    prediction_dx = prediction[:, :, 1:] - prediction[:, :, :-1]
    target_dx = target[:, :, 1:] - target[:, :, :-1]
    weight_dx = torch.minimum(confidence[:, :, 1:], confidence[:, :, :-1])
    prediction_dy = prediction[:, 1:, :] - prediction[:, :-1, :]
    target_dy = target[:, 1:, :] - target[:, :-1, :]
    weight_dy = torch.minimum(confidence[:, 1:, :], confidence[:, :-1, :])

    channels = prediction.shape[0]
    loss_dx = (torch.abs(prediction_dx - target_dx) * weight_dx).sum()
    loss_dx = loss_dx / (weight_dx.sum() * channels + eps)
    loss_dy = (torch.abs(prediction_dy - target_dy) * weight_dy).sum()
    loss_dy = loss_dy / (weight_dy.sum() * channels + eps)
    return 0.5 * (loss_dx + loss_dy)


_loss_utils = gaussian_avatar_module("utils.loss_utils")

l1_loss = _loss_utils.l1_loss
ssim = _loss_utils.ssim
