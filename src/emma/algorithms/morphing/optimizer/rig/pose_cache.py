"""Qualified RouteCore FLAME pose-cache installation primitive."""

from __future__ import annotations

import torch

from emma.algorithms.morphing.optimizer.rig.pose_state import apply_cached_flame_mesh_state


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


__all__ = ["install_mv_pose_mesh_state_cache"]
