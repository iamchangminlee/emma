"""Validate the calibrated views, refinement settings and avatar state."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from emma.inputs.animation import read_motion_frame
from emma.optimization.settings import PAPER_SETTINGS


class FirstSurfaceError(RuntimeError):
    """Raised when the visible surface cannot be safely refined."""


@torch.no_grad()
def verify_source_timestep_motion(gaussians, source_path: str, timestep: int) -> None:
    """Fitting changes identity while retaining the source pose and expression."""
    path = Path(source_path) / "flame_param" / f"{timestep:05d}.npz"
    params = gaussians.flame_param
    frame = read_motion_frame(path, params["expr"].shape[-1])
    for field, expected in frame.items():
        if field not in params:
            raise FirstSurfaceError(f"missing FLAME motion field: {field}")
        actual = params[field][timestep]
        reference = torch.as_tensor(expected, device=actual.device, dtype=actual.dtype)
        if actual.shape != reference.shape or not torch.allclose(actual, reference, atol=1e-6, rtol=0):
            raise FirstSurfaceError(f"source FLAME motion differs at frame {timestep}: {field}")


def validate_arguments(arguments: argparse.Namespace) -> None:
    rig = PAPER_SETTINGS.camera
    if (arguments.camera_ids != rig.camera_ids or not arguments.front_camera_json
            or arguments.front_id != rig.front_view_id or arguments.ga_timestep != rig.ga_timestep):
        raise FirstSurfaceError("refinement requires the calibrated views and neutral timestep")
    if arguments.expected_source_iteration < 0:
        raise FirstSurfaceError("expected_source_iteration cannot be negative")
    for name in ("checkpoint", "front_image", "front_reliable_protect_mask", "textured_mesh_obj",
                 "vhap_param", "front_camera_json", "front_motion_npz", "side_motion_npz"):
        path = Path(getattr(arguments, name))
        if not path.is_file() or path.is_symlink():
            raise FirstSurfaceError(f"missing or redirected {name}: {path}")
    if not Path(arguments.source_path).is_dir():
        raise NotADirectoryError(arguments.source_path)
    if Path(arguments.checkpoint).resolve() == Path(arguments.joint_checkpoint).resolve():
        raise FirstSurfaceError("source and final checkpoints must be distinct")


def surface_tensors(gaussians):
    """Gaussian attributes and their FLAME binding, including the original motion."""
    for name in ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation",
                 "binding", "binding_counter"):
        yield name, getattr(gaussians, name)
    for name in ("flame_param", "flame_param_orig"):
        for key, value in (getattr(gaussians, name, None) or {}).items():
            if isinstance(value, torch.Tensor):
                yield f"{name}.{key}", value


def freeze_surface(gaussians):
    """Only SH0 and opacity are enabled later by the two Adam phases."""
    if gaussians.flame_model is not None:
        gaussians.flame_model.requires_grad_(False)
    initial = {}
    for name, tensor in surface_tensors(gaussians):
        if tensor.is_leaf:
            tensor.requires_grad_(False)
        initial[name] = tensor.detach().clone()
    return initial


@torch.no_grad()
def validate_surface(gaussians, initial, selected, max_opacity):
    """Only selected colors and bounded opacity increases may change."""
    current = dict(surface_tensors(gaussians))
    for name, before in initial.items():
        after = current.get(name)
        if after is None or after.shape != before.shape:
            raise FirstSurfaceError(f"missing or resized surface attribute: {name}")
        if name in ("_features_dc", "_opacity"):
            if not torch.isfinite(after).all() or not torch.equal(after[~selected], before[~selected]):
                raise FirstSurfaceError(f"non-finite or unselected change in {name}")
        elif not torch.equal(after, before):
            raise FirstSurfaceError(f"fixed surface attribute changed: {name}")
        elif name.startswith("_") and not torch.isfinite(after).all():
            raise FirstSurfaceError(f"non-finite surface attribute: {name}")

    original = initial["_opacity"][selected]
    final = current["_opacity"][selected]
    cap = original.sigmoid().clamp_min(max_opacity)
    if (final < original).any() or (final.sigmoid() > cap + 1e-7).any():
        raise FirstSurfaceError("selected opacity decreased or exceeded its cap")
