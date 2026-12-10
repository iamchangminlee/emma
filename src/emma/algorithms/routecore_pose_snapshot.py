"""Qualified native RouteCore FLAME pose snapshot."""

from __future__ import annotations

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


__all__ = ["snapshot_flame_pose"]
