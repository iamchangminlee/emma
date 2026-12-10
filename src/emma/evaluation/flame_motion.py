"""External FLAME motion loading used by EMMS evaluation."""

from __future__ import annotations

import glob
import os

import numpy as np
import torch


@torch.no_grad()
def apply_external_flame_motion_fields(gaussians, motion_dir, fields):
    if gaussians.binding is None or gaussians.flame_param is None:
        return
    if not motion_dir:
        return
    if not os.path.isdir(motion_dir):
        raise FileNotFoundError(f"External FLAME motion dir not found: {motion_dir}")

    selected = [f.strip() for f in fields.split(",") if f.strip()]
    valid = {"translation", "rotation", "neck_pose", "jaw_pose", "eyes_pose", "expr"}
    unknown = sorted(set(selected) - valid)
    if unknown:
        raise ValueError(f"Unknown --flame_motion_fields entries: {unknown}; valid={sorted(valid)}")
    if not selected:
        raise ValueError("--flame_motion_source_dir requires non-empty --flame_motion_fields")

    npz_paths = sorted(glob.glob(os.path.join(motion_dir, "*.npz")))
    if not npz_paths:
        raise RuntimeError(f"No external FLAME motion npz files found in {motion_dir}")

    T = len(npz_paths)
    old_T = int(gaussians.flame_param[selected[0]].shape[0])
    if T > old_T:
        time_fields = {"translation", "rotation", "neck_pose", "jaw_pose", "eyes_pose", "expr", "dynamic_offset"}
        for key in time_fields:
            if key not in gaussians.flame_param:
                continue
            value = gaussians.flame_param[key]
            if value.shape[0] != old_T:
                continue
            pad = value[-1:].expand(T - old_T, *value.shape[1:]).clone()
            gaussians.flame_param[key] = torch.cat([value, pad], dim=0)
        gaussians.num_timesteps = T

    T = min(T, int(gaussians.flame_param[selected[0]].shape[0]))
    copied = {field: 0 for field in selected}
    for t, npz_path in enumerate(npz_paths[:T]):
        data = np.load(npz_path)
        for field in selected:
            if field not in data or field not in gaussians.flame_param:
                continue
            target = gaussians.flame_param[field][t]
            value = torch.from_numpy(data[field]).to(device=target.device, dtype=target.dtype)
            if value.dim() == target.dim() + 1 and value.shape[0] == 1:
                value = value[0]
            if value.shape != target.shape:
                raise RuntimeError(
                    f"External {field} mismatch at t={t}: {tuple(value.shape)} vs {tuple(target.shape)} from {npz_path}"
                )
            gaussians.flame_param[field][t] = value
            copied[field] += 1

    if gaussians.flame_param_orig is not None:
        gaussians.flame_param_orig = {k: v.detach().clone() for k, v in gaussians.flame_param.items()}

    gaussians.select_mesh_by_timestep(0)
    print(
        "[INFO] Applied external FLAME motion fields: "
        f"dir={motion_dir}, fields={selected}, frames={T}, copied={copied}"
    )


__all__ = ["apply_external_flame_motion_fields"]
