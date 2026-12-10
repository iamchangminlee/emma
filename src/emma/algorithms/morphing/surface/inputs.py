"""Frozen command and file contract for first-surface refinement."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch


class FirstSurfaceError(RuntimeError):
    """Raised when the frozen first-surface contract cannot be satisfied."""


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


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_provenance(path: str | Path) -> dict[str, str]:
    if not path:
        return {"path": "", "sha256": ""}
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {"path": str(resolved), "sha256": sha256_file(resolved)}


def validate_arguments(arguments: argparse.Namespace) -> None:
    exact = {
        "--camera-ids must be 0-15": arguments.camera_ids == "0-15",
        "--front-id does not match camera mode": arguments.front_id
        == (16 if arguments.front_camera_json else 8),
        "--ga-timestep must be 0": arguments.ga_timestep == 0,
        "--max-opacity must be exactly 0.995": abs(
            arguments.max_opacity - 0.995
        )
        <= 1.0e-12,
    }
    failed = [message for message, passed in exact.items() if not passed]
    if failed:
        raise FirstSurfaceError("; ".join(failed))
    if arguments.expected_source_iteration < 0:
        raise FirstSurfaceError("--expected-source-iteration cannot be negative")
    if not arguments.required_source_run_tag:
        raise FirstSurfaceError("--required-source-run-tag cannot be empty")
    if arguments.phase_a_epochs <= 0 or arguments.phase_b_epochs <= 0:
        raise FirstSurfaceError("both phases require at least one epoch")
    positive = (
        "phase_a_sh0_lr",
        "phase_b_sh0_lr",
        "phase_b_opacity_lr",
        "rgb_weight",
        "coverage_weight",
    )
    if any(float(getattr(arguments, name)) <= 0.0 for name in positive):
        raise FirstSurfaceError("learning rates and loss weights must be positive")
    if not 0.0 < arguments.alpha_floor < 1.0:
        raise FirstSurfaceError("--alpha-floor must be in (0, 1)")
    if arguments.min_deficit <= 0.0:
        raise FirstSurfaceError("--min-deficit must be positive")
    if (
        arguments.surface_depth_band <= 0.0
        or arguments.max_local_depth_range <= 0.0
    ):
        raise FirstSurfaceError("depth thresholds must be positive")
    if not 0.0 < arguments.mesh_fg_threshold <= 1.0:
        raise FirstSurfaceError("--mesh-fg-threshold must be in (0, 1]")
    if arguments.boundary_margin < 0:
        raise FirstSurfaceError("--boundary-margin cannot be negative")
    if not 0.0 <= arguments.front_reliable_threshold <= 1.0:
        raise FirstSurfaceError("--front-reliable-threshold must be in [0, 1]")
    if not 0.0 <= arguments.mass_epsilon <= 1.0e-7:
        raise FirstSurfaceError("--mass-epsilon must be in [0, 1e-7]")
    if arguments.max_mass_conservation_relative_error <= 0.0:
        raise FirstSurfaceError("mass-conservation tolerance must be positive")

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
        "template_mesh",
    ):
        value = getattr(arguments, name)
        if value and not Path(value).is_file():
            raise FileNotFoundError(value)
    if not Path(arguments.source_path).is_dir():
        raise NotADirectoryError(arguments.source_path)
    if checkpoint_iteration(arguments.checkpoint) != arguments.expected_source_iteration:
        raise FirstSurfaceError("source checkpoint iteration mismatch")
    destinations = {
        str(Path(arguments.checkpoint).resolve()),
        str(Path(arguments.color_checkpoint).resolve()),
        str(Path(arguments.joint_checkpoint).resolve()),
    }
    if len(destinations) != 3:
        raise FirstSurfaceError(
            "source, color-only, and joint checkpoints must be distinct"
        )


def load_backend_arguments(arguments: argparse.Namespace, output_dir: Path) -> Any:
    """Translate the typed EMMS command into the detached renderer namespace."""

    return SimpleNamespace(
        checkpoint=arguments.checkpoint,
        source_path=arguments.source_path,
        out_dir=str(output_dir),
        vhap_param=arguments.vhap_param,
        vhap_template_mesh="",
        flame_motion_source_dir="",
        flame_motion_fields="",
        ga_mv_camera_ids=arguments.camera_ids,
        ga_mv_timestep=arguments.ga_timestep,
        ga_mv_front_camera_ids=(
            "" if arguments.front_camera_json else str(arguments.front_id)
        ),
        ga_mv_front_gt_path=arguments.front_image,
        ga_mv_extra_front_camera_json=arguments.front_camera_json,
        ga_mv_front_motion_npz=arguments.front_motion_npz,
        ga_mv_front_motion_fields=arguments.front_motion_fields,
        ga_mv_side_motion_npz=arguments.side_motion_npz,
        ga_mv_side_motion_fields=arguments.side_motion_fields,
        white_background=True,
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


def tensor_max_abs_difference(
    current: torch.Tensor, reference: torch.Tensor
) -> float:
    if current.shape != reference.shape:
        return float("inf")
    if current.numel() == 0:
        return 0.0
    return float((current.detach() - reference).abs().max().item())


def invariant_report(
    gaussians: Any,
    initial: dict[str, Any],
    selected: torch.Tensor,
    *,
    allow_selected_opacity: bool,
    max_opacity: float,
) -> dict[str, Any]:
    references = initial["attributes"]
    checks: dict[str, bool] = {}
    differences: dict[str, Any] = {}
    for name in FIXED_GLOBAL_ATTRIBUTES:
        current = getattr(gaussians, name).detach()
        reference = references[name]
        checks[f"{name}_exact"] = torch.equal(current, reference)
        differences[f"{name}_max_abs_change"] = tensor_max_abs_difference(
            current, reference
        )

    current_dc = gaussians._features_dc.detach()
    reference_dc = references["_features_dc"]
    checks["nonselected_sh0_exact"] = torch.equal(
        current_dc[~selected], reference_dc[~selected]
    )
    differences["nonselected_sh0_max_abs_change"] = tensor_max_abs_difference(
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
    opacity_difference = (
        "nonselected_opacity_max_abs_change"
        if allow_selected_opacity
        else "phase_a_all_opacity_max_abs_change"
    )
    checks[opacity_check] = torch.equal(
        current_opacity[opacity_mask], reference_opacity[opacity_mask]
    )
    differences[opacity_difference] = tensor_max_abs_difference(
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
        checks["selected_opacity_did_not_exceed_initial_or_0_995"] = bool(
            (selected_alpha <= allowed_alpha + 1.0e-7).all().item()
        )
        differences["selected_opacity_raw_delta_min"] = float(
            (selected_raw - initial_raw).min().item()
        )
        differences["selected_opacity_alpha_max"] = float(
            selected_alpha.max().item()
        )

    checks["binding_exact"] = torch.equal(
        gaussians.binding.detach(), initial["binding"]
    )
    checks["binding_counter_exact"] = torch.equal(
        gaussians.binding_counter.detach(), initial["binding_counter"]
    )
    differences["binding_changed"] = int(
        (gaussians.binding.detach() != initial["binding"]).sum().item()
    )
    differences["binding_counter_changed"] = int(
        (gaussians.binding_counter.detach() != initial["binding_counter"])
        .sum()
        .item()
    )
    checks["gaussian_count_exact"] = int(gaussians.get_xyz.shape[0]) == initial[
        "count"
    ]
    checks["active_sh_degree_exact"] = (
        int(gaussians.active_sh_degree) == initial["active_sh_degree"]
    )
    differences["gaussian_count_delta"] = (
        int(gaussians.get_xyz.shape[0]) - initial["count"]
    )

    flame_differences: dict[str, float] = {}
    for mapping_name, mapping in initial["flame"].items():
        current_mapping = getattr(gaussians, mapping_name, None)
        for key, reference in mapping.items():
            current = (
                current_mapping.get(key)
                if isinstance(current_mapping, dict)
                else None
            )
            check_name = f"{mapping_name}.{key}_exact"
            if not isinstance(current, torch.Tensor):
                checks[check_name] = False
                flame_differences[f"{mapping_name}.{key}"] = float("inf")
                continue
            checks[check_name] = torch.equal(current.detach(), reference)
            flame_differences[f"{mapping_name}.{key}"] = (
                tensor_max_abs_difference(current.detach(), reference)
            )
    differences["flame_max_abs_change"] = max(
        flame_differences.values(), default=0.0
    )
    differences["flame_fields"] = flame_differences
    checks["all_gaussian_attributes_finite"] = all(
        bool(torch.isfinite(getattr(gaussians, name).detach()).all().item())
        for name in GAUSSIAN_ATTRIBUTES
    )
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "differences": differences,
    }


def enforce_invariants(stage: str, report: dict[str, Any]) -> None:
    if report["passed"]:
        return
    failed = [name for name, passed in report["checks"].items() if not passed]
    raise FirstSurfaceError(
        f"{stage} exact attribute invariant violation: {failed}"
    )
