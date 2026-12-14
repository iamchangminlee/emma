"""Confidence-weighted RGB and image-gradient losses for the side views."""

from __future__ import annotations

import torch

from emma.external.gaussian_avatar import gaussian_avatar_module


def weighted_l1_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    confidence: torch.Tensor,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """Mean absolute RGB error normalized by confidence mass."""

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
