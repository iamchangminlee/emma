"""Qualified native FLAME pose application and restoration."""

from __future__ import annotations

import torch

from emma.algorithms.morphing.optimizer.rig.pose_state import apply_cached_flame_mesh_state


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


__all__ = ["apply_view_flame_pose", "restore_flame_pose"]

