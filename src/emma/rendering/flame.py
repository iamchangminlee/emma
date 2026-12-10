"""Load FLAME identity, motion, and templates for rendering."""

from __future__ import annotations

import glob
import os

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


def load_obj_vertices(obj_path, device, dtype):
    verts = []
    with open(obj_path, "r") as f:
        for line in f:
            if not line.startswith("v "):
                continue
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not verts:
        raise RuntimeError(f"No vertices found in OBJ: {obj_path}")
    return torch.tensor(verts, device=device, dtype=dtype)


@torch.no_grad()
def replace_flame_template_with_obj(gaussians, obj_path, zero_shape_and_static_offset=True, zero_motion=False):
    if gaussians.binding is None or gaussians.flame_param is None:
        return
    if not obj_path:
        return
    if not os.path.exists(obj_path):
        raise FileNotFoundError(f"VHAP template mesh not found: {obj_path}")

    template = gaussians.flame_model.v_template
    obj_verts = load_obj_vertices(obj_path, device=template.device, dtype=template.dtype)
    if obj_verts.shape != template.shape:
        raise RuntimeError(f"VHAP template vertex mismatch: {tuple(obj_verts.shape)} vs {tuple(template.shape)}")

    gaussians.flame_model.v_template.data.copy_(obj_verts)

    if zero_shape_and_static_offset:
        gaussians.flame_param["shape"] = torch.zeros_like(gaussians.flame_param["shape"])
        gaussians.flame_param["static_offset"] = torch.zeros_like(gaussians.flame_param["static_offset"])
        if "delta_static_offset" in gaussians.flame_param:
            gaussians.flame_param["delta_static_offset"] = torch.zeros_like(gaussians.flame_param["delta_static_offset"])

    if zero_motion:
        for key in ("translation", "rotation", "neck_pose", "jaw_pose", "eyes_pose", "expr", "dynamic_offset"):
            if key in gaussians.flame_param:
                gaussians.flame_param[key].zero_()

    if gaussians.flame_param_orig is not None:
        gaussians.flame_param_orig = {k: v.detach().clone() for k, v in gaussians.flame_param.items()}

    gaussians.select_mesh_by_timestep(0)
    print(f"[INFO] Replaced FLAME template with VHAP OBJ: {obj_path}")
    if zero_shape_and_static_offset:
        print("[INFO] Zeroed shape/static_offset to avoid double-counting the fitted VHAP mesh.")
    if zero_motion:
        print("[INFO] Zeroed FLAME motion/expression/dynamic_offset for fitted VHAP OBJ template.")
