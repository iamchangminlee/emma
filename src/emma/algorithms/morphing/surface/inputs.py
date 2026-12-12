"""Validate the calibrated views, refinement settings and avatar state."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from emma.optimization.settings import FirstSurfaceRecipe


class FirstSurfaceError(RuntimeError):
    """Raised when the visible surface cannot be safely refined."""


GAUSSIAN_ATTRIBUTES = (
    "_xyz",
    "_features_dc",
    "_features_rest",
    "_scaling",
    "_rotation",
    "_opacity",
)
FIXED_GLOBAL_ATTRIBUTES = (
    "_xyz",
    "_features_rest",
    "_scaling",
    "_rotation",
)


def checkpoint_iteration(path: str | Path) -> int:
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, (tuple, list)) or len(checkpoint) != 2:
        raise FirstSurfaceError(f"unsupported checkpoint container: {path}")
    try:
        iteration = int(checkpoint[1])
    except (TypeError, ValueError) as error:
        raise FirstSurfaceError(
            f"checkpoint iteration is not an integer: {path}"
        ) from error
    if iteration < 0:
        raise FirstSurfaceError(f"checkpoint iteration is negative: {iteration}")
    return iteration


@torch.no_grad()
def verify_source_timestep_motion(
    gaussians,
    source_path: str,
    timestep: int,
    atol: float = 1.0e-6,
) -> None:
    """Verify runtime motion against the source dataset while keeping target identity."""
    motion_path = Path(source_path) / "flame_param" / f"{int(timestep):05d}.npz"
    if not motion_path.is_file():
        raise FileNotFoundError(f"Source FLAME motion not found: {motion_path}")
    source = np.load(motion_path)
    max_error = 0.0
    for key in (
        "translation",
        "rotation",
        "neck_pose",
        "jaw_pose",
        "eyes_pose",
        "expr",
    ):
        if key not in source or key not in gaussians.flame_param:
            raise RuntimeError(f"Missing source timestep motion field: {key}")
        expected = torch.from_numpy(source[key]).to(
            device=gaussians.flame_param[key].device,
            dtype=gaussians.flame_param[key].dtype,
        )
        if expected.ndim > 1 and expected.shape[0] == 1:
            expected = expected[0]
        actual = gaussians.flame_param[key][int(timestep)]
        if actual.shape != expected.shape:
            raise RuntimeError(
                f"Source timestep field shape mismatch for {key}: "
                f"{tuple(actual.shape)} vs {tuple(expected.shape)}"
            )
        error = float((actual - expected).abs().max().item())
        max_error = max(max_error, error)
    if max_error > atol:
        raise RuntimeError(
            f"Runtime FLAME timestep {timestep} does not match source motion: "
            f"max_abs_error={max_error:.3e} > {atol:.3e}"
        )


def validate_arguments(arguments: argparse.Namespace, settings: FirstSurfaceRecipe) -> None:
    if (arguments.camera_ids != "0-15" or not arguments.front_camera_json
            or arguments.front_id != 16 or arguments.ga_timestep != 0):
        raise FirstSurfaceError("expected cameras 0–15 and calibrated front view 16 at timestep 0")
    if arguments.expected_source_iteration < 0:
        raise FirstSurfaceError("expected_source_iteration cannot be negative")
    for name, value in vars(settings).items():
        if not math.isfinite(value):
            raise FirstSurfaceError(f"FirstSurfaceRecipe.{name} must be finite")
    for name in (
        "phase_a_epochs", "phase_b_epochs", "phase_a_sh0_lr", "phase_b_sh0_lr",
        "phase_b_opacity_lr", "rgb_weight", "coverage_weight", "min_deficit",
        "surface_depth_band", "max_local_depth_range", "max_mass_conservation_relative_error",
    ):
        if getattr(settings, name) <= 0:
            raise FirstSurfaceError(f"FirstSurfaceRecipe.{name} must be positive")
    for name in ("alpha_floor", "max_opacity"):
        if not 0.0 < getattr(settings, name) < 1.0:
            raise FirstSurfaceError(f"FirstSurfaceRecipe.{name} must be in (0, 1)")
    if not 0.0 < settings.mesh_fg_threshold <= 1.0:
        raise FirstSurfaceError("FirstSurfaceRecipe.mesh_fg_threshold must be in (0, 1]")
    if settings.boundary_margin < 0:
        raise FirstSurfaceError("FirstSurfaceRecipe.boundary_margin cannot be negative")
    if not 0.0 <= settings.front_reliable_threshold <= 1.0:
        raise FirstSurfaceError("FirstSurfaceRecipe.front_reliable_threshold must be in [0, 1]")
    if not 0.0 <= settings.mass_epsilon < 1.0:
        raise FirstSurfaceError("FirstSurfaceRecipe.mass_epsilon must be in [0, 1)")

    for value in (
        arguments.checkpoint,
        arguments.front_image,
        arguments.front_reliable_protect_mask,
        arguments.textured_mesh_obj,
    ):
        if not Path(value).is_file():
            raise FileNotFoundError(value)
    for name in (
        "vhap_param",
        "front_camera_json",
        "front_motion_npz",
        "side_motion_npz",
    ):
        value = getattr(arguments, name)
        if value and not Path(value).is_file():
            raise FileNotFoundError(value)
    if not Path(arguments.source_path).is_dir():
        raise NotADirectoryError(arguments.source_path)
    destinations = {
        str(Path(arguments.checkpoint).resolve()),
        str(Path(arguments.joint_checkpoint).resolve()),
    }
    if len(destinations) != 2:
        raise FirstSurfaceError(
            "source and final checkpoints must be distinct"
        )


def freeze_validation_state(gaussians: Any, detach_fixed_pose: Any) -> None:
    for name in GAUSSIAN_ATTRIBUTES:
        value = getattr(gaussians, name, None)
        if isinstance(value, torch.Tensor):
            value.requires_grad_(False)
    for mapping_name in ("flame_param", "flame_param_orig"):
        mapping = getattr(gaussians, mapping_name, None)
        if isinstance(mapping, dict):
            for value in mapping.values():
                if isinstance(value, torch.Tensor) and value.is_leaf:
                    value.requires_grad_(False)
    flame_model = getattr(gaussians, "flame_model", None)
    if flame_model is not None:
        flame_model.requires_grad_(False)
    detach_fixed_pose(gaussians)


def snapshot_invariant_state(gaussians: Any) -> dict[str, Any]:
    flame: dict[str, Any] = {}
    for mapping_name in ("flame_param", "flame_param_orig"):
        mapping = getattr(gaussians, mapping_name, None)
        if isinstance(mapping, dict):
            flame[mapping_name] = {
                key: value.detach().clone()
                for key, value in mapping.items()
                if isinstance(value, torch.Tensor)
            }
    return {
        "attributes": {
            name: getattr(gaussians, name).detach().clone()
            for name in GAUSSIAN_ATTRIBUTES
        },
        "binding": gaussians.binding.detach().clone(),
        "binding_counter": gaussians.binding_counter.detach().clone(),
        "flame": flame,
        "count": int(gaussians.get_xyz.shape[0]),
        "active_sh_degree": int(gaussians.active_sh_degree),
    }


def enforce_invariants(
    phase: str,
    gaussians: Any,
    initial: dict[str, Any],
    selected: torch.Tensor,
    *,
    allow_selected_opacity: bool,
    max_opacity: float,
) -> None:
    references = initial["attributes"]
    checks: dict[str, bool] = {}
    for name in FIXED_GLOBAL_ATTRIBUTES:
        current = getattr(gaussians, name).detach()
        reference = references[name]
        checks[f"{name}_exact"] = torch.equal(current, reference)

    current_dc = gaussians._features_dc.detach()
    reference_dc = references["_features_dc"]
    checks["nonselected_sh0_exact"] = torch.equal(
        current_dc[~selected], reference_dc[~selected]
    )

    current_opacity = gaussians._opacity.detach()
    reference_opacity = references["_opacity"]
    opacity_mask = ~selected if allow_selected_opacity else torch.ones_like(selected)
    opacity_check = (
        "nonselected_opacity_exact"
        if allow_selected_opacity
        else "phase_a_all_opacity_exact"
    )
    checks[opacity_check] = torch.equal(
        current_opacity[opacity_mask], reference_opacity[opacity_mask]
    )
    if allow_selected_opacity:
        selected_raw = current_opacity[selected, 0]
        initial_raw = reference_opacity[selected, 0]
        selected_alpha = torch.sigmoid(selected_raw)
        checks["selected_opacity_raw_never_decreased"] = bool(
            (selected_raw >= initial_raw).all().item()
        )
        allowed_alpha = torch.maximum(
            torch.sigmoid(initial_raw),
            torch.full_like(initial_raw, max_opacity),
        )
        checks["selected_opacity_within_initial_or_configured_cap"] = bool(
            (selected_alpha <= allowed_alpha + 1.0e-7).all().item()
        )

    checks["binding_exact"] = torch.equal(
        gaussians.binding.detach(), initial["binding"]
    )
    checks["binding_counter_exact"] = torch.equal(
        gaussians.binding_counter.detach(), initial["binding_counter"]
    )
    checks["gaussian_count_exact"] = int(gaussians.get_xyz.shape[0]) == initial[
        "count"
    ]
    checks["active_sh_degree_exact"] = (
        int(gaussians.active_sh_degree) == initial["active_sh_degree"]
    )
    for mapping_name, mapping in initial["flame"].items():
        current_mapping = getattr(gaussians, mapping_name, None)
        for key, reference in mapping.items():
            current = (
                current_mapping.get(key)
                if isinstance(current_mapping, dict)
                else None
            )
            check_name = f"{mapping_name}.{key}_exact"
            checks[check_name] = isinstance(current, torch.Tensor) and torch.equal(
                current.detach(), reference
            )
    checks["all_gaussian_attributes_finite"] = all(
        bool(torch.isfinite(getattr(gaussians, name).detach()).all().item())
        for name in GAUSSIAN_ATTRIBUTES
    )
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise FirstSurfaceError(f"{phase} exact attribute invariant violation: {failed}")
