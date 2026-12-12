"""Restore trainable Gaussian parameters and FLAME triangle bindings."""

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


def load_checkpoint(gaussians, opt, checkpoint_path, different_data=False, *, expected_iteration=None):
    checkpoint = torch.load(checkpoint_path)
    if not isinstance(checkpoint, (tuple, list)) or len(checkpoint) != 2:
        raise ValueError(f"Unsupported Gaussian checkpoint: {checkpoint_path}")
    model_params, first_iter = checkpoint
    if expected_iteration is not None and int(first_iter) != expected_iteration:
        raise ValueError(f"Expected iteration {expected_iteration}, found {first_iter} in {checkpoint_path}")
    gaussians.restore(model_params, opt, different_data)
    ensure_gaussian_trainable_tensors(gaussians)
    print(f"[INFO] Loaded checkpoint: {checkpoint_path} (iter={first_iter})")
