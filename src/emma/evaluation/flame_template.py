"""FLAME template-OBJ loading used by EMMS evaluation."""

from __future__ import annotations

import os

import torch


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


__all__ = ["load_obj_vertices", "replace_flame_template_with_obj"]
