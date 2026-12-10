"""Cache fixed FLAME mesh states for repeated neutral-view optimization.

The approved EMMS optimization reuses only two neutral FLAME poses across its
17 supervision cameras.  Capturing the derived mesh state once per pose avoids
re-running FLAME inside every optimization epoch without changing gradients or
scientific state.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import torch


MESH_STATE_ATTRIBUTES = (
    "face_center",
    "face_orien_mat",
    "face_scaling",
    "face_orien_quat",
    "verts",
    "verts_cano",
)


@torch.no_grad()
def capture_flame_pose_mesh_state(
    gaussians: Any, timestep: int
) -> dict[str, Any]:
    """Clone the pose parameters and all renderer-facing derived mesh tensors."""

    pose_keys = (
        "translation",
        "rotation",
        "neck_pose",
        "jaw_pose",
        "eyes_pose",
        "expr",
    )
    return {
        "timestep": int(timestep),
        "pose": {
            key: gaussians.flame_param[key][timestep].detach().clone()
            for key in pose_keys
            if key in gaussians.flame_param
        },
        "mesh": {
            name: getattr(gaussians, name).detach().clone()
            for name in MESH_STATE_ATTRIBUTES
            if hasattr(gaussians, name)
            and torch.is_tensor(getattr(gaussians, name))
        },
    }


@torch.no_grad()
def apply_flame_pose_mesh_state(
    gaussians: Any, state: dict[str, Any]
) -> None:
    """Restore one previously captured pose and derived mesh state."""

    timestep = int(state["timestep"])
    for key, value in state["pose"].items():
        gaussians.flame_param[key][timestep] = value
    for name, value in state["mesh"].items():
        setattr(gaussians, name, value)
    gaussians.timestep = timestep


@torch.no_grad()
def precompute_flame_pose_mesh_states(
    gaussians: Any,
    timestep: int,
    poses: Iterable[Any],
    apply_pose: Callable[[Any, int, Any], None],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build one cached mesh state per distinct pose object, then restore base."""

    base_state = capture_flame_pose_mesh_state(gaussians, timestep)
    states_by_pose: dict[int | None, dict[str, Any]] = {}
    view_states: list[dict[str, Any]] = []
    for pose in poses:
        key = None if pose is None else id(pose)
        if key not in states_by_pose:
            apply_flame_pose_mesh_state(gaussians, base_state)
            apply_pose(gaussians, timestep, pose)
            states_by_pose[key] = capture_flame_pose_mesh_state(
                gaussians, timestep
            )
        view_states.append(states_by_pose[key])
    apply_flame_pose_mesh_state(gaussians, base_state)
    print(
        "[INFO] Cached fixed FLAME mesh states: "
        f"views={len(view_states)}, unique_poses={len(states_by_pose)}"
    )
    return view_states, base_state


@contextmanager
def cached_flame_pose_mesh_state(
    gaussians: Any,
    state: dict[str, Any],
    base_state: dict[str, Any],
) -> Iterator[None]:
    """Temporarily apply a cached state and restore the base on every exit."""

    apply_flame_pose_mesh_state(gaussians, state)
    try:
        yield
    finally:
        apply_flame_pose_mesh_state(gaussians, base_state)


__all__ = [
    "MESH_STATE_ATTRIBUTES",
    "apply_flame_pose_mesh_state",
    "cached_flame_pose_mesh_state",
    "capture_flame_pose_mesh_state",
    "precompute_flame_pose_mesh_states",
]
