"""Qualified RouteCore FLAME mesh-state capture primitive."""

from __future__ import annotations

import torch

from emma.algorithms.morphing.optimizer.rig.pose_snapshot import snapshot_flame_pose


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


__all__ = ["capture_flame_mesh_state"]
