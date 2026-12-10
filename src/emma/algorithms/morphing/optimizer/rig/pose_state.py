"""Qualified native cached RouteCore FLAME mesh-state application."""

from __future__ import annotations

import torch


@torch.no_grad()
def apply_cached_flame_mesh_state(gaussians, state):
    timestep = int(state["timestep"])
    for key, value in state["pose"].items():
        gaussians.flame_param[key][timestep] = value
    for name, value in state["mesh"].items():
        setattr(gaussians, name, value)
    gaussians.timestep = timestep
    gaussians._active_cached_flame_mesh_state = state


__all__ = ["apply_cached_flame_mesh_state"]

