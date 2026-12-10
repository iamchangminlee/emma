"""Qualified checkpoint-restore closure for RouteCore."""

from __future__ import annotations

import torch


def ensure_gaussian_trainable_tensors(gaussians):
    for name in (
        "_xyz",
        "_features_dc",
        "_features_rest",
        "_scaling",
        "_rotation",
        "_opacity",
    ):
        tensor = getattr(gaussians, name, None)
        if torch.is_tensor(tensor):
            tensor.requires_grad_(True)


def load_checkpoint(gaussians, opt, checkpoint_path, different_data=False):
    model_params, first_iter = torch.load(checkpoint_path)
    gaussians.restore(model_params, opt, different_data)
    ensure_gaussian_trainable_tensors(gaussians)
    print(f"[INFO] Loaded checkpoint: {checkpoint_path} (iter={first_iter})")


__all__ = ["ensure_gaussian_trainable_tensors", "load_checkpoint"]
