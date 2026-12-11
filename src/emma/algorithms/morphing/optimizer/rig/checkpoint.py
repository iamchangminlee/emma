"""Restore trainable Gaussian parameters and read FLAME triangle bindings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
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


def load_binding(checkpoint: Path) -> np.ndarray:
    """FLAME face index for every Gaussian in the input checkpoint."""
    model, _ = torch.load(str(checkpoint), map_location="cpu")
    return model[7].detach().long().cpu().numpy()
