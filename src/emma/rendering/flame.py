"""Load FLAME identity and motion for rendering."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def replace_flame_shape_static_from_npz(gaussians, npz_path):
    if gaussians.binding is None or gaussians.flame_param is None:
        return
    if not npz_path:
        return
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"VHAP canonical FLAME params not found: {npz_path}")

    data = np.load(npz_path)
    device = gaussians.flame_param["shape"].device
    dtype = gaussians.flame_param["shape"].dtype

    if "shape" in data:
        shape = torch.from_numpy(data["shape"]).to(device=device, dtype=dtype)
        if shape.shape != gaussians.flame_param["shape"].shape:
            raise RuntimeError(f"VHAP shape mismatch: {tuple(shape.shape)} vs {tuple(gaussians.flame_param['shape'].shape)}")
        gaussians.flame_param["shape"] = shape

    if "static_offset" in data:
        static_offset = torch.from_numpy(data["static_offset"]).to(device=device, dtype=gaussians.flame_param["static_offset"].dtype)
        target_static_shape = gaussians.flame_param["static_offset"].shape
        if static_offset.shape != target_static_shape and static_offset.dim() == 3 and static_offset.shape[0] == 1:
            static_offset = static_offset[0]
        if static_offset.shape != target_static_shape:
            raise RuntimeError(
                f"VHAP static_offset mismatch: {tuple(static_offset.shape)} vs {tuple(target_static_shape)}"
            )
        gaussians.flame_param["static_offset"] = static_offset
        if "delta_static_offset" in gaussians.flame_param:
            gaussians.flame_param["delta_static_offset"] = torch.zeros_like(gaussians.flame_param["delta_static_offset"])

    # The canonical VHAP file is only an identity source here.  Keep the
    # per-timestep pose/expression/translation from the sequence; otherwise
    # timestep 0 gets overwritten by the canonical neutral/open-jaw pose.

    if gaussians.flame_param_orig is not None:
        gaussians.flame_param_orig = {k: v.detach().clone() for k, v in gaussians.flame_param.items()}

    gaussians.select_mesh_by_timestep(0)
    print(f"[INFO] Loaded VHAP canonical FLAME shape/static_offset: {npz_path}")


@torch.no_grad()
def apply_external_flame_motion_fields(gaussians, motion_dir):
    """Replace the six tracked fields while keeping the fitted identity and binding."""
    from emma.inputs.animation import EXACT_MOTION_FIELDS, read_motion_frame

    files = sorted(Path(motion_dir).glob("*.npz"))
    if not files:
        raise ValueError(f"no FLAME motion in {motion_dir}")
    params = gaussians.flame_param
    count = len(files)
    current = len(params["expr"])
    if count > current:
        for key in (*EXACT_MOTION_FIELDS, "dynamic_offset"):
            if key in params:
                value = params[key]
                pad = value[-1:].expand(count - current, *value.shape[1:])
                params[key] = torch.cat([value, pad], dim=0)
        gaussians.num_timesteps = count

    for t, path in enumerate(files):
        frame = read_motion_frame(path, params["expr"].shape[1])
        for name, value in frame.items():
            target = params[name][t]
            if value.shape != target.shape:
                raise ValueError(f"{path}: {name} has shape {value.shape}, expected {tuple(target.shape)}")
            target.copy_(torch.from_numpy(value))

    if gaussians.flame_param_orig is not None:
        gaussians.flame_param_orig = {key: value.detach().clone() for key, value in params.items()}
    gaussians.select_mesh_by_timestep(0)
    print(f"[INFO] Applied external FLAME motion fields: dir={motion_dir}, frames={count}")
