"""Apply the fitted FLAME identity independently of the animation controls."""

import numpy as np
import torch

from emma.inputs.animation import EXACT_MOTION_FIELDS


def load_fitted_identity(params, path):
    with np.load(path, allow_pickle=False) as fit:
        for key in ("shape", "static_offset"):
            target = params[key]
            value = torch.from_numpy(fit[key]).to(target)
            if value.shape == (1, *target.shape):
                value = value[0]
            elif target.shape == (1, *value.shape):
                value = value[None]
            if value.shape != target.shape:
                raise ValueError(f"{path}: {key} has shape {tuple(value.shape)}, expected {tuple(target.shape)}")
            params[key] = value
    if "delta_static_offset" in params:
        params["delta_static_offset"] = torch.zeros_like(params["delta_static_offset"])


@torch.no_grad()
def apply_fitted_flame(gaussians, identity, motion=None):
    """Keep the original pose sequence for fitting, or use verified [T, D] motion for export."""
    params = gaussians.flame_param
    load_fitted_identity(params, identity)
    if motion is not None:
        count = len(motion["expr"])
        for key in EXACT_MOTION_FIELDS:
            target = params[key]
            expected = (count, *target.shape[1:])
            if motion[key].shape != expected:
                raise ValueError(f"FLAME {key} has shape {motion[key].shape}, expected {expected}")
            params[key] = torch.from_numpy(motion[key]).to(target)
        if "dynamic_offset" in params:
            offset = params["dynamic_offset"]
            params["dynamic_offset"] = offset.new_zeros((count, *offset.shape[1:]))
        gaussians.num_timesteps = count

    if gaussians.flame_param_orig is not None:
        gaussians.flame_param_orig = {key: value.detach().clone() for key, value in params.items()}
    gaussians.select_mesh_by_timestep(0)
