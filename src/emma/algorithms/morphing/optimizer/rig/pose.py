"""Apply and cache FLAME poses during optimization."""

from __future__ import annotations

import os

import numpy as np
import torch


@torch.no_grad()
def snapshot_flame_pose(gaussians, timestep):
    active_state = getattr(
        gaussians, "_active_cached_flame_mesh_state", None
    )
    if (
        active_state is not None
        and int(active_state["timestep"]) == int(timestep)
    ):
        return {"__cached_flame_mesh_state__": active_state}
    keys = ("translation", "rotation", "neck_pose", "jaw_pose", "eyes_pose", "expr")
    return {k: gaussians.flame_param[k][timestep].detach().clone() for k in keys if k in gaussians.flame_param}


@torch.no_grad()
def apply_cached_flame_mesh_state(gaussians, state):
    timestep = int(state["timestep"])
    for key, value in state["pose"].items():
        gaussians.flame_param[key][timestep] = value
    for name, value in state["mesh"].items():
        setattr(gaussians, name, value)
    gaussians.timestep = timestep
    gaussians._active_cached_flame_mesh_state = state


_CACHED_FLAME_MESH_ATTRS = (
    "face_center",
    "face_orien_mat",
    "face_scaling",
    "face_orien_quat",
    "verts",
    "verts_cano",
)


@torch.no_grad()
def capture_flame_mesh_state(gaussians, timestep):
    return {
        "timestep": int(timestep),
        "pose": snapshot_flame_pose(gaussians, timestep),
        "mesh": {
            name: getattr(gaussians, name).detach().clone()
            for name in _CACHED_FLAME_MESH_ATTRS
            if hasattr(gaussians, name) and torch.is_tensor(getattr(gaussians, name))
        },
    }


@torch.no_grad()
def apply_view_flame_pose(gaussians, timestep, pose):
    cache_timestep = getattr(
        gaussians, "_flame_pose_mesh_state_cache_timestep", None
    )
    cache_by_pose = getattr(
        gaussians, "_flame_pose_mesh_state_cache_by_pose", None
    )
    pose_key = None if pose is None else id(pose)
    if (
        cache_by_pose is not None
        and cache_timestep == int(timestep)
        and pose_key in cache_by_pose
    ):
        apply_cached_flame_mesh_state(gaussians, cache_by_pose[pose_key])
        return
    if pose is None:
        gaussians.select_mesh_by_timestep(timestep)
        gaussians._active_cached_flame_mesh_state = None
        return
    if pose.get("_zero_translation", False) and "translation" in gaussians.flame_param:
        gaussians.flame_param["translation"][timestep] = torch.zeros_like(gaussians.flame_param["translation"][timestep])
    if "translation" in pose and pose["translation"] is not None and "translation" in gaussians.flame_param:
        gaussians.flame_param["translation"][timestep] = pose["translation"]
    if pose.get("_zero_rotation", False) and "rotation" in gaussians.flame_param:
        gaussians.flame_param["rotation"][timestep] = torch.zeros_like(gaussians.flame_param["rotation"][timestep])
    elif "rotation" in pose and pose["rotation"] is not None and "rotation" in gaussians.flame_param:
        gaussians.flame_param["rotation"][timestep] = pose["rotation"]
    if pose.get("_zero_neck_pose", False) and "neck_pose" in gaussians.flame_param:
        gaussians.flame_param["neck_pose"][timestep] = torch.zeros_like(gaussians.flame_param["neck_pose"][timestep])
    elif "neck_pose" in pose and pose["neck_pose"] is not None and "neck_pose" in gaussians.flame_param:
        gaussians.flame_param["neck_pose"][timestep] = pose["neck_pose"]
    if pose.get("_zero_jaw_pose", False) and "jaw_pose" in gaussians.flame_param:
        gaussians.flame_param["jaw_pose"][timestep] = torch.zeros_like(gaussians.flame_param["jaw_pose"][timestep])
    elif "jaw_pose" in pose and pose["jaw_pose"] is not None and "jaw_pose" in gaussians.flame_param:
        gaussians.flame_param["jaw_pose"][timestep] = pose["jaw_pose"]
    if pose.get("_zero_eyes_pose", False) and "eyes_pose" in gaussians.flame_param:
        gaussians.flame_param["eyes_pose"][timestep] = torch.zeros_like(gaussians.flame_param["eyes_pose"][timestep])
    elif "eyes_pose" in pose and pose["eyes_pose"] is not None and "eyes_pose" in gaussians.flame_param:
        gaussians.flame_param["eyes_pose"][timestep] = pose["eyes_pose"]
    if pose.get("_zero_expr", False) and "expr" in gaussians.flame_param:
        gaussians.flame_param["expr"][timestep] = torch.zeros_like(gaussians.flame_param["expr"][timestep])
    if "expr" in pose and pose["expr"] is not None and "expr" in gaussians.flame_param:
        alpha = float(pose.get("_expr_scale", 1.0))
        base_expr = gaussians.flame_param["expr"][timestep]
        gaussians.flame_param["expr"][timestep] = base_expr * (1.0 - alpha) + pose["expr"] * alpha
    gaussians.select_mesh_by_timestep(timestep)
    gaussians._active_cached_flame_mesh_state = None


@torch.no_grad()
def restore_flame_pose(gaussians, timestep, snapshot):
    cached_state = snapshot.get("__cached_flame_mesh_state__", None)
    if cached_state is not None:
        apply_cached_flame_mesh_state(gaussians, cached_state)
        return
    for k, v in snapshot.items():
        gaussians.flame_param[k][timestep] = v
    gaussians.select_mesh_by_timestep(timestep)
    gaussians._active_cached_flame_mesh_state = None


@torch.no_grad()
def install_mv_pose_mesh_state_cache(
    gaussians, mv_items, base_timestep, view_states, base_state
):
    if gaussians is None or view_states is None or base_state is None:
        return
    gaussians._flame_pose_mesh_state_cache_timestep = int(base_timestep)
    gaussians._flame_pose_mesh_state_cache_by_pose = {
        (None if item[3] is None else id(item[3])): state
        for item, state in zip(mv_items, view_states)
    }
    apply_cached_flame_mesh_state(gaussians, base_state)


def load_ga_scene_motion_pose(npz_path, fields):
    npz_path = str(npz_path or "")
    if not npz_path:
        return None
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"GA-scene motion npz not found: {npz_path}")
    selected = {
        token.strip()
        for token in str(fields or "").replace(";", ",").split(",")
        if token.strip()
    }
    data = np.load(npz_path)
    pose = {}
    for key in ("translation", "rotation", "neck_pose", "jaw_pose", "eyes_pose", "expr"):
        if key not in selected or key not in data:
            continue
        value = data[key]
        if value.ndim > 1 and value.shape[0] == 1:
            value = value[0]
        pose[key] = torch.from_numpy(value).float().cuda()
    if not pose:
        raise RuntimeError(
            f"No requested FLAME motion fields found in {npz_path}: {sorted(selected)}"
        )
    return pose
