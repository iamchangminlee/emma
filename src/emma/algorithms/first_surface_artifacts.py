"""Checkpoint and report serialization for first-surface refinement."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from emma.algorithms.first_surface_contract import (
    FirstSurfaceError,
    file_provenance,
    sha256_file,
)


def save_checkpoint(gaussians: Any, path: Path, iteration: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save((gaussians.capture(), iteration), path)
    if not path.is_file() or path.stat().st_size <= 0:
        raise FirstSurfaceError(f"checkpoint was not written: {path}")


def write_selection_artifact(
    *,
    path: Path,
    selected: torch.Tensor,
    aggregate_mass: torch.Tensor,
    per_camera_mass: torch.Tensor,
    per_camera_membership: torch.Tensor,
    selected_view_count: torch.Tensor,
    mass_epsilon: float,
    records: list[dict[str, Any]],
) -> None:
    np.savez_compressed(
        path,
        selected_surface_stack=(
            selected.detach().cpu().numpy().astype(np.uint8)
        ),
        aggregate_surface_jacobian_mass=(
            aggregate_mass.detach().cpu().numpy().astype(np.float32)
        ),
        per_camera_surface_jacobian_mass=(
            per_camera_mass.detach().cpu().numpy().astype(np.float32)
        ),
        per_camera_current_surface=(
            per_camera_membership.detach().cpu().numpy().astype(np.uint8)
        ),
        selected_view_count=(
            selected_view_count.detach().cpu().numpy().astype(np.uint8)
        ),
        mass_epsilon=np.asarray(mass_epsilon, dtype=np.float64),
        problem_pixels_per_camera=np.asarray(
            [int(record["problem"].sum().item()) for record in records],
            dtype=np.int64,
        ),
        stable_pixels_per_camera=np.asarray(
            [int(record["stable"].sum().item()) for record in records],
            dtype=np.int64,
        ),
        rgb_pixels_per_camera=np.asarray(
            [int(record["rgb_pixels"].sum().item()) for record in records],
            dtype=np.int64,
        ),
    )


def build_summary(
    *,
    arguments: argparse.Namespace,
    source_iteration: int,
    final_iteration: int,
    flame_timestep: Any,
    selected_timestep: int,
    loaded_camera_ids: list[int],
    gaussian_count: int,
    selected: torch.Tensor,
    gradient_update_selection: torch.Tensor,
    dropped_numeric_mass: float,
    conservation: list[dict[str, Any]],
    records: list[dict[str, Any]],
    total_problem_pixels: int,
    total_rgb_pixels: int,
    color_invariants: dict[str, Any],
    joint_invariants: dict[str, Any],
    metrics: dict[str, Any],
    selection_path: Path,
    history_path: Path,
    color_checkpoint: Path,
    joint_checkpoint: Path,
    output_dir: Path,
) -> dict[str, Any]:
    source_record = file_provenance(arguments.checkpoint)
    final_record = file_provenance(joint_checkpoint)
    target_texture_record = file_provenance(arguments.textured_mesh_obj)
    target_template_record = file_provenance(arguments.template_mesh)
    vhap_record = file_provenance(arguments.vhap_param)
    front_image_record = file_provenance(arguments.front_image)
    front_camera_record = file_provenance(arguments.front_camera_json)
    front_motion_record = file_provenance(arguments.front_motion_npz)
    side_motion_record = file_provenance(arguments.side_motion_npz)
    selection_count = int(selected.sum().item())

    return {
        "character": arguments.character,
        "status": "passed",
        "provenance": {
            "source_checkpoint": {
                **source_record,
                "captured_iteration": source_iteration,
                "required_source_run_tag": arguments.required_source_run_tag,
            },
            "final_checkpoint": {
                **final_record,
                "captured_iteration": final_iteration,
            },
            "target_texture_mesh": target_texture_record,
            "target_template_mesh": target_template_record,
            "vhap_param": vhap_record,
            "front_image": front_image_record,
            "front_camera": {
                "id": arguments.front_id,
                "camera_ids": arguments.camera_ids,
                "json": front_camera_record["path"],
                "json_sha256": front_camera_record["sha256"],
            },
            "front_motion": {
                **front_motion_record,
                "fields": arguments.front_motion_fields,
            },
            "side_motion": {
                **side_motion_record,
                "fields": arguments.side_motion_fields,
            },
        },
        "source": {
            "checkpoint": source_record["path"],
            "checkpoint_sha256": source_record["sha256"],
            "required_run_tag": arguments.required_source_run_tag,
            "checkpoint_iteration": source_iteration,
            "actual_ga_timestep": arguments.ga_timestep,
            "scene_selected_timestep": int(selected_timestep),
            "verified_source_timestep_motion": flame_timestep,
            "camera_ids": sorted(loaded_camera_ids),
            "front_camera": arguments.front_id,
        },
        "detection": {
            "definition": (
                "stable target-mesh interior where the existing center-depth "
                "first-surface-alpha diagnostic's full-scene current-surface "
                "T*alpha contribution is below alpha_floor*mesh_alpha by min_deficit"
            ),
            "stable_interior": (
                "mesh face with mesh_alpha threshold, silhouette erosion, and no "
                "target-mesh depth discontinuity"
            ),
            "alpha_floor": arguments.alpha_floor,
            "min_deficit": arguments.min_deficit,
            "surface_depth_band": arguments.surface_depth_band,
            "problem_pixels": total_problem_pixels,
            "problem_pixels_per_camera": {
                str(record["camera_id"]): int(record["problem"].sum().item())
                for record in records
            },
        },
        "selection": {
            "definition": (
                "union over cameras 0-15 of positive differentiable-rasterizer "
                "Jacobian T*alpha mass restricted to the same per-camera "
                "center-depth surface set used by first-surface alpha before"
            ),
            "selected_gaussians": selection_count,
            "total_gaussians": gaussian_count,
            "selected_fraction": selection_count / max(gaussian_count, 1),
            "mass_epsilon": arguments.mass_epsilon,
            "discarded_numeric_mass": dropped_numeric_mass,
            "filters_applied": [],
            "owner_pixel_or_view_gates": False,
            "selection_arrays_editable_reused": False,
            "mass_conservation": conservation,
        },
        "target": {
            "front_inside_projected_front_reliable_protect_mask": (
                "aligned stylized front RGB"
            ),
            "front_elsewhere": "textured mesh RGB",
            "non_front_cameras": "textured mesh RGB",
            "front_reliable_pixels": int(
                next(
                    record["front_reliable"].sum().item()
                    for record in records
                    if record["camera_id"] == arguments.front_id
                )
            ),
        },
        "optimization": {
            "gradient_modulation": not arguments.disable_gradient_modulation,
            "parameter_update_gaussians": int(
                gradient_update_selection.sum().item()
            ),
            "topology": "fixed",
            "gradient_accumulation": (
                f"all {len(records)} configured views, then exactly one step per epoch"
            ),
            "rgb_mask": (
                "fixed baseline stable foreground with positive exact selected-stack "
                "contribution"
            ),
            "rgb_pixels": total_rgb_pixels,
            "coverage_mask": "fixed detected low-alpha pixels",
            "phase_a": {
                "trainable": (
                    ["all loss-connected SH0"]
                    if arguments.disable_gradient_modulation
                    else ["selected SH0"]
                ),
                "epochs": arguments.phase_a_epochs,
                "sh0_lr": arguments.phase_a_sh0_lr,
            },
            "phase_b": {
                "trainable": (
                    ["all loss-connected SH0", "all loss-connected opacity"]
                    if arguments.disable_gradient_modulation
                    else ["selected SH0", "selected opacity"]
                ),
                "epochs": arguments.phase_b_epochs,
                "sh0_lr": arguments.phase_b_sh0_lr,
                "opacity_lr": arguments.phase_b_opacity_lr,
                "opacity_monotonic_each_epoch": True,
                "max_new_opacity": arguments.max_opacity,
                "preexisting_higher_opacity": "preserved without decrease",
            },
            "frozen": [
                "xyz",
                "scaling",
                "rotation",
                "SH-rest",
                "binding",
                "FLAME",
                *(
                    []
                    if arguments.disable_gradient_modulation
                    else ["all nonselected Gaussian attributes"]
                ),
            ],
        },
        "invariants": {
            "phase_a": color_invariants,
            "phase_b": joint_invariants,
        },
        "metrics": metrics,
        "artifacts": {
            "color_checkpoint": str(color_checkpoint),
            "color_checkpoint_sha256": sha256_file(color_checkpoint),
            "joint_checkpoint": str(joint_checkpoint.resolve()),
            "joint_checkpoint_sha256": final_record["sha256"],
            "final_checkpoint": final_record["path"],
            "final_checkpoint_sha256": final_record["sha256"],
            "selection_arrays": str(selection_path),
            "history": str(history_path),
            "html": str(output_dir / "index.html"),
        },
        "arguments": vars(arguments),
    }


__all__ = ["build_summary", "save_checkpoint", "write_selection_artifact"]
