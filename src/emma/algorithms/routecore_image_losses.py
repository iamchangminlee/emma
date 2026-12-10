"""Thin bindings to pinned GaussianAvatar image-loss primitives."""

from __future__ import annotations

from emma.external.gaussian_avatar import gaussian_avatar_module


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


__all__ = [
    "LOSS_UTILS_SHA256",
    "_ssim",
    "create_window",
    "gaussian",
    "l1_loss",
    "ssim",
]
