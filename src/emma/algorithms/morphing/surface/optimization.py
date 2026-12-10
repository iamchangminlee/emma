"""Two-phase A20/B20 optimization loop for first-surface refinement."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as functional

from emma.algorithms.morphing.subdivision.select_parents import _posed_view
from emma.algorithms.morphing.surface.inputs import (
    FirstSurfaceError,
    freeze_validation_state,
)


def configure_trainable_state(
    gaussians: Any, *, optimize_opacity: bool, detach_fixed_pose: Any
) -> None:
    freeze_validation_state(gaussians, detach_fixed_pose)
    gaussians._features_dc.requires_grad_(True)
    gaussians._opacity.requires_grad_(optimize_opacity)


@torch.no_grad()
def project_trainable_state(
    *,
    features_dc: torch.Tensor,
    opacity: torch.Tensor,
    initial_features_dc: torch.Tensor,
    initial_opacity: torch.Tensor,
    selected: torch.Tensor,
    optimize_opacity: bool,
    max_opacity: float,
    previous_opacity: torch.Tensor | None = None,
) -> None:
    """Project Adam output back onto the exact A/B trainable subspace."""

    features_dc.data[~selected] = initial_features_dc[~selected]
    if not optimize_opacity:
        opacity.data.copy_(initial_opacity)
        return
    opacity.data[~selected] = initial_opacity[~selected]
    max_raw_scalar = torch.logit(
        torch.tensor(max_opacity, device=opacity.device, dtype=opacity.dtype)
    )
    max_raw = torch.maximum(
        initial_opacity,
        torch.full_like(initial_opacity, max_raw_scalar),
    )
    monotonic_floor = (
        initial_opacity if previous_opacity is None else previous_opacity
    )
    proposed = torch.maximum(
        opacity.data[selected], monotonic_floor[selected]
    )
    opacity.data[selected] = torch.minimum(proposed, max_raw[selected])


def write_history(
    path: Path,
    phase_a_history: list[dict[str, Any]],
    phase_b_history: list[dict[str, Any]],
) -> None:
    document = {
        "accumulation": (
            "one optimizer step after all configured GA views per epoch"
        ),
        "phase_a_color_only": phase_a_history,
        "phase_b_joint": phase_b_history,
    }
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def run_phase(
    *,
    phase: str,
    gaussians: Any,
    records: list[dict[str, Any]],
    selected: torch.Tensor,
    initial: dict[str, Any],
    pipeline: Any,
    background: torch.Tensor,
    epochs: int,
    sh0_lr: float,
    opacity_lr: float,
    optimize_opacity: bool,
    rgb_weight: float,
    coverage_weight: float,
    alpha_floor: float,
    max_opacity: float,
    phase_a_history: list[dict[str, Any]],
    phase_b_history: list[dict[str, Any]],
    history_path: Path,
    base_mesh_state: dict[str, Any],
    backend: SimpleNamespace,
) -> list[dict[str, Any]]:
    configure_trainable_state(
        gaussians,
        optimize_opacity=optimize_opacity,
        detach_fixed_pose=backend.detach_fixed_pose,
    )
    groups = [{"params": [gaussians._features_dc], "lr": sh0_lr}]
    if optimize_opacity:
        groups.append({"params": [gaussians._opacity], "lr": opacity_lr})
    optimizer = torch.optim.Adam(groups)
    total_rgb_pixels = sum(
        int(record["rgb_pixels"].sum().item()) for record in records
    )
    total_problem_pixels = sum(
        int(record["problem"].sum().item()) for record in records
    )
    if total_rgb_pixels <= 0:
        raise FirstSurfaceError(
            "selected contributors influence no stable foreground RGB pixel"
        )
    if optimize_opacity and total_problem_pixels <= 0:
        raise FirstSurfaceError("coverage loss has no detected low-alpha pixel")

    history: list[dict[str, Any]] = []
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        rgb_numerator_value = 0.0
        coverage_numerator_value = 0.0
        rendered_views = 0
        for record in records:
            with cached_flame_pose_mesh_state(
                gaussians,
                record["pose_mesh_state"],
                base_mesh_state,
            ):
                prediction = backend.render(
                    record["camera"], gaussians, pipeline, background
                )["render"].float()
                rgb_pixels = record["rgb_pixels"]
                rgb_numerator = (
                    (prediction - record["target"])
                    .abs()
                    .mean(dim=0)[rgb_pixels]
                    .sum()
                )
                view_loss = rgb_weight * rgb_numerator / total_rgb_pixels
                rgb_numerator_value += float(rgb_numerator.detach().item())
                if optimize_opacity:
                    surface_alpha = backend.render_contribution_alpha(
                        gaussians,
                        record["camera"],
                        record["surface"],
                        pipeline,
                    )
                    deficit = functional.relu(
                        alpha_floor * record["mesh_alpha"] - surface_alpha
                    )
                    coverage_numerator = deficit[0, record["problem"]].sum()
                    view_loss = (
                        view_loss
                        + coverage_weight
                        * coverage_numerator
                        / total_problem_pixels
                    )
                    coverage_numerator_value += float(
                        coverage_numerator.detach().item()
                    )
                view_loss.backward()
            rendered_views += 1

        if rendered_views != len(records):
            raise FirstSurfaceError(
                f"{phase} accumulated {rendered_views} views, "
                f"expected {len(records)}"
            )
        if gaussians._features_dc.grad is None:
            raise FirstSurfaceError(f"{phase} produced no SH0 gradient")
        gaussians._features_dc.grad[~selected] = 0
        if not bool(
            torch.isfinite(gaussians._features_dc.grad[selected]).all().item()
        ):
            raise FirstSurfaceError(f"{phase} SH0 gradient is non-finite")
        sh0_gradient_max = float(
            gaussians._features_dc.grad[selected].abs().max().item()
        )

        opacity_gradient_max = 0.0
        if optimize_opacity:
            if gaussians._opacity.grad is None:
                raise FirstSurfaceError(f"{phase} produced no opacity gradient")
            gaussians._opacity.grad[~selected] = 0
            if not bool(
                torch.isfinite(gaussians._opacity.grad[selected]).all().item()
            ):
                raise FirstSurfaceError(
                    f"{phase} opacity gradient is non-finite"
                )
            opacity_gradient_max = float(
                gaussians._opacity.grad[selected].abs().max().item()
            )

        previous_opacity = (
            gaussians._opacity.detach().clone() if optimize_opacity else None
        )
        optimizer.step()
        project_trainable_state(
            features_dc=gaussians._features_dc,
            opacity=gaussians._opacity,
            initial_features_dc=initial["attributes"]["_features_dc"],
            initial_opacity=initial["attributes"]["_opacity"],
            selected=selected,
            optimize_opacity=optimize_opacity,
            max_opacity=max_opacity,
            previous_opacity=previous_opacity,
        )
        opacity_step_delta_min = 0.0
        if optimize_opacity:
            opacity_step_delta_min = float(
                (
                    gaussians._opacity.detach()[selected]
                    - previous_opacity[selected]
                )
                .min()
                .item()
            )
            if opacity_step_delta_min < 0.0:
                raise FirstSurfaceError(
                    f"{phase} opacity decreased in epoch {epoch + 1}"
                )

        rgb_loss = rgb_numerator_value / total_rgb_pixels
        coverage_loss = (
            coverage_numerator_value / total_problem_pixels
            if optimize_opacity
            else 0.0
        )
        entry = {
            "epoch": epoch + 1,
            "phase": phase,
            "views_accumulated": rendered_views,
            "optimizer_steps": 1,
            "rgb_pixels": total_rgb_pixels,
            "problem_pixels": total_problem_pixels,
            "rgb_loss": rgb_loss,
            "coverage_loss": coverage_loss,
            "weighted_loss": (
                rgb_weight * rgb_loss
                + (coverage_weight * coverage_loss if optimize_opacity else 0.0)
            ),
            "selected_sh0_gradient_abs_max": sh0_gradient_max,
            "selected_opacity_gradient_abs_max": opacity_gradient_max,
            "selected_opacity_raw_step_delta_min": opacity_step_delta_min,
        }
        history.append(entry)
        (phase_b_history if optimize_opacity else phase_a_history).append(entry)
        write_history(history_path, phase_a_history, phase_b_history)
        print(
            f"[{phase}] epoch={epoch + 1:03d}/{epochs:03d} "
            f"rgb={rgb_loss:.7f} coverage={coverage_loss:.7f} "
            f"views={len(records)} step=1"
        )
    return history


def resize_rgb(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if image.shape[-2:] == (height, width):
        return image
    return functional.interpolate(
        image.unsqueeze(0),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )[0]


@torch.no_grad()
def build_records(
    *,
    gaussians: Any,
    indexed_items: list[tuple[int, Any]],
    timestep: int,
    textured_mesh: Any,
    front_reliable_mesh: Any,
    front_reference: torch.Tensor,
    arguments: argparse.Namespace,
    pipeline: Any,
    background: torch.Tensor,
    backend: SimpleNamespace,
) -> list[dict[str, Any]]:
    mesh_renderer = backend.TexturedMeshRenderer()
    reliable_renderer = backend.TexturedMeshRenderer()
    records: list[dict[str, Any]] = []
    for camera_number, item in indexed_items:
        _name, camera, _ground_truth, pose, _confidence = item
        with _posed_view(gaussians, timestep, pose):
            baseline = (
                backend.render(camera, gaussians, pipeline, background)["render"]
                .float()
                .clamp(0, 1)
            )
            mesh_rgb, mesh_alpha, mesh_depth_ndc, face_id = (
                backend.render_target_mesh(
                    mesh_renderer, textured_mesh, gaussians, camera
                )
            )
            mesh_depth = backend.ndc_to_camera_depth(mesh_depth_ndc, camera)
            surface, _deep, _front, _on_mesh = (
                backend.classify_gaussian_centers(
                    gaussians,
                    camera,
                    mesh_depth,
                    mesh_alpha,
                    arguments.surface_depth_band,
                )
            )
            surface_alpha = backend.render_contribution_alpha(
                gaussians, camera, surface, pipeline
            ).detach()

            foreground = (face_id >= 0) & (
                mesh_alpha[0] >= arguments.mesh_fg_threshold
            )
            depth_boundary = backend.depth_discontinuity_mask(
                mesh_depth,
                foreground,
                arguments.max_local_depth_range,
            )
            stable = (
                backend.erode(foreground, arguments.boundary_margin)
                & ~depth_boundary
            )
            deficit = (
                arguments.alpha_floor * mesh_alpha - surface_alpha
            ).clamp_min(0.0)
            problem = stable & (deficit[0] >= arguments.min_deficit)

            front_reliable = torch.zeros_like(stable)
            target = mesh_rgb.detach()
            if camera_number == arguments.front_id:
                reliable_rgb, reliable_alpha, *_ = backend.render_target_mesh(
                    reliable_renderer,
                    front_reliable_mesh,
                    gaussians,
                    camera,
                )
                front_reliable = (
                    reliable_rgb.mean(dim=0)
                    >= arguments.front_reliable_threshold
                ) & (reliable_alpha[0] >= arguments.mesh_fg_threshold)
                aligned_front = resize_rgb(
                    front_reference,
                    int(mesh_rgb.shape[-2]),
                    int(mesh_rgb.shape[-1]),
                )
                target = torch.where(
                    front_reliable.unsqueeze(0), aligned_front, mesh_rgb
                )

        records.append(
            {
                "camera_id": int(camera_number),
                "camera": camera,
                "pose": pose,
                "baseline": baseline.detach(),
                "mesh_rgb": mesh_rgb.detach(),
                "mesh_alpha": mesh_alpha.detach(),
                "mesh_depth": mesh_depth.detach(),
                "face_id": face_id.detach(),
                "surface": surface.detach(),
                "surface_alpha_before": surface_alpha.detach(),
                "stable": stable.detach(),
                "depth_boundary": depth_boundary.detach(),
                "deficit_before": deficit.detach(),
                "problem": problem.detach(),
                "front_reliable": front_reliable.detach(),
                "target": target.detach(),
            }
        )
    return records


def select_surface_stack(
    *,
    gaussians: Any,
    records: list[dict[str, Any]],
    timestep: int,
    pipeline: Any,
    arguments: argparse.Namespace,
    backend: SimpleNamespace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    device = gaussians.get_xyz.device
    count = int(gaussians.get_xyz.shape[0])
    camera_slots = max(int(record["camera_id"]) for record in records) + 1
    per_camera_mass = torch.zeros(
        (camera_slots, count),
        device=device,
        dtype=gaussians.get_xyz.dtype,
    )
    per_camera_membership = torch.zeros(
        (camera_slots, count), device=device, dtype=torch.bool
    )
    conservation: list[dict[str, Any]] = []
    all_gaussians = torch.ones(count, device=device, dtype=torch.bool)

    for record in records:
        camera_number = int(record["camera_id"])
        problem = record["problem"]
        with _posed_view(gaussians, timestep, record["pose"]):
            mass, _first, _second = backend.contributor_moments(
                gaussians,
                record["camera"],
                pipeline,
                problem,
                record["target"],
            )
            total_alpha = backend.render_contribution_alpha(
                gaussians,
                record["camera"],
                all_gaussians,
                pipeline,
            ).detach()
        surface_mass = mass * record["surface"].to(dtype=mass.dtype)
        per_camera_mass[camera_number] = surface_mass.detach()
        per_camera_membership[camera_number] = record["surface"]
        checks: dict[str, Any] = {}
        pairs = (
            (
                "full_scene",
                float(mass.sum().item()),
                float(total_alpha[0, problem].sum().item()),
            ),
            (
                "current_surface",
                float(surface_mass.sum().item()),
                float(record["surface_alpha_before"][0, problem].sum().item()),
            ),
        )
        for label, jacobian_mass, rendered_mass in pairs:
            absolute_error = abs(jacobian_mass - rendered_mass)
            relative_error = absolute_error / max(rendered_mass, 1.0e-8)
            passed = (
                absolute_error <= arguments.mass_epsilon
                or relative_error
                <= arguments.max_mass_conservation_relative_error
            )
            checks[label] = {
                "jacobian_mass": jacobian_mass,
                "rendered_contribution_mass": rendered_mass,
                "absolute_error": absolute_error,
                "relative_error": relative_error,
                "passed": passed,
            }
            if not passed:
                raise FirstSurfaceError(
                    f"{label} mass conservation failed for camera "
                    f"{camera_number:02d}"
                )
        conservation.append(
            {
                "camera_id": camera_number,
                "problem_pixels": int(problem.sum().item()),
                **checks,
            }
        )
        print(
            f"[first-surface-select] camera={camera_number:02d} "
            f"problem={int(problem.sum().item())} "
            f"surface_mass={float(surface_mass.sum().item()):.6f} "
            f"contributors={int((surface_mass > arguments.mass_epsilon).sum().item())}"
        )

    aggregate_mass = per_camera_mass.sum(dim=0)
    selected = aggregate_mass > arguments.mass_epsilon
    if not bool(selected.any()):
        raise FirstSurfaceError(
            "no current-surface contributor has positive Jacobian mass"
        )
    return selected, per_camera_mass, per_camera_membership, conservation


@torch.no_grad()
def attach_selected_influence(
    *,
    gaussians: Any,
    records: list[dict[str, Any]],
    selected: torch.Tensor,
    timestep: int,
    pipeline: Any,
    mass_epsilon: float,
    backend: SimpleNamespace,
) -> None:
    for record in records:
        with _posed_view(gaussians, timestep, record["pose"]):
            influence = backend.render_contribution_alpha(
                gaussians,
                record["camera"],
                selected,
                pipeline,
            ).detach()
        record["selected_influence_before"] = influence
        record["rgb_pixels"] = record["stable"] & (
            influence[0] > mass_epsilon
        )


@torch.no_grad()
def capture_render_state(
    *,
    gaussians: Any,
    records: list[dict[str, Any]],
    timestep: int,
    pipeline: Any,
    background: torch.Tensor,
    backend: SimpleNamespace,
) -> dict[int, dict[str, torch.Tensor]]:
    state: dict[int, dict[str, torch.Tensor]] = {}
    for record in records:
        with _posed_view(gaussians, timestep, record["pose"]):
            state[int(record["camera_id"])] = {
                "rgb": (
                    backend.render(
                        record["camera"], gaussians, pipeline, background
                    )["render"]
                    .float()
                    .clamp(0, 1)
                    .detach()
                ),
                "surface_alpha": (
                    backend.render_contribution_alpha(
                        gaussians,
                        record["camera"],
                        record["surface"],
                        pipeline,
                    )
                    .float()
                    .clamp(0, 1)
                    .detach()
                ),
            }
    return state


def _state_metrics(
    record: dict[str, Any],
    state: dict[str, torch.Tensor],
    alpha_floor: float,
) -> dict[str, Any]:
    rgb_pixels = record["rgb_pixels"]
    problem = record["problem"]
    rgb_error = (state["rgb"] - record["target"]).abs().mean(dim=0)
    deficit = (
        alpha_floor * record["mesh_alpha"] - state["surface_alpha"]
    ).clamp_min(0)
    return {
        "rgb_pixels": int(rgb_pixels.sum().item()),
        "rgb_l1_sum": float(rgb_error[rgb_pixels].sum().item()),
        "rgb_l1_mean": (
            float(rgb_error[rgb_pixels].mean().item())
            if bool(rgb_pixels.any())
            else 0.0
        ),
        "problem_pixels": int(problem.sum().item()),
        "coverage_deficit_sum": float(deficit[0, problem].sum().item()),
        "coverage_deficit_mean": (
            float(deficit[0, problem].mean().item())
            if bool(problem.any())
            else 0.0
        ),
    }


def build_metrics(
    records: list[dict[str, Any]],
    states: dict[str, dict[int, dict[str, torch.Tensor]]],
    alpha_floor: float,
) -> dict[str, Any]:
    cameras: dict[str, Any] = {}
    aggregate = {
        name: {
            "rgb_pixels": 0,
            "rgb_l1_sum": 0.0,
            "problem_pixels": 0,
            "coverage_deficit_sum": 0.0,
        }
        for name in states
    }
    for record in records:
        camera_number = int(record["camera_id"])
        cameras[str(camera_number)] = {}
        for name, state in states.items():
            metric = _state_metrics(record, state[camera_number], alpha_floor)
            cameras[str(camera_number)][name] = metric
            for key in aggregate[name]:
                aggregate[name][key] += metric[key]
    for metric in aggregate.values():
        metric["rgb_l1_mean"] = metric["rgb_l1_sum"] / max(
            metric["rgb_pixels"], 1
        )
        metric["coverage_deficit_mean"] = metric[
            "coverage_deficit_sum"
        ] / max(metric["problem_pixels"], 1)
    return {"aggregate": aggregate, "cameras": cameras}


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
