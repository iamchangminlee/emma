"""Confidence-weighted photometric objectives used by RouteCore.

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


def weighted_spurious_gradient_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    confidence: torch.Tensor,
    margin: float = 0.01,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """Penalize only image transitions stronger than the target supports."""

    confidence = _aligned_confidence(confidence, prediction)
    prediction_dx = (prediction[:, :, 1:] - prediction[:, :, :-1]).abs()
    target_dx = (target[:, :, 1:] - target[:, :, :-1]).abs()
    weight_dx = torch.minimum(confidence[:, :, 1:], confidence[:, :, :-1])
    prediction_dy = (prediction[:, 1:, :] - prediction[:, :-1, :]).abs()
    target_dy = (target[:, 1:, :] - target[:, :-1, :]).abs()
    weight_dy = torch.minimum(confidence[:, 1:, :], confidence[:, :-1, :])

    channels = prediction.shape[0]
    excess_dx = F.relu(prediction_dx - target_dx - float(margin))
    excess_dy = F.relu(prediction_dy - target_dy - float(margin))
    loss_dx = (excess_dx * weight_dx).sum() / (
        weight_dx.sum() * channels + eps
    )
    loss_dy = (excess_dy * weight_dy).sum() / (
        weight_dy.sum() * channels + eps
    )
    return 0.5 * (loss_dx + loss_dy)


LOSS_UTILS_SHA256 = (
    "53e4824dd41f847bd9c1ce146162886d1d63460acafbfed9db1f3d84dfe63f5f"
)
_loss_utils = gaussian_avatar_module(
    "utils.loss_utils", sha256=LOSS_UTILS_SHA256
)

l1_loss = _loss_utils.l1_loss
gaussian = _loss_utils.gaussian
create_window = _loss_utils.create_window
ssim = _loss_utils.ssim
_ssim = _loss_utils._ssim


def canonical_mvc_sh_smooth_regularization(gaussians, args):
    weight = float(getattr(args, "canonical_mvc_sh_smooth_weight", 0.0))
    if weight <= 0.0:
        return None
    feats = getattr(gaussians, "_features_rest", None)
    if feats is None or not torch.is_tensor(feats) or feats.numel() == 0:
        return None
    return weight * feats.pow(2).mean()
