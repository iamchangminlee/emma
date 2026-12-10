"""View records, surface selection, and metrics for first-surface refinement."""

from __future__ import annotations

import argparse
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as functional

from emma.algorithms.morphing.surface.inputs import FirstSurfaceError
from emma.algorithms.morphing.subdivision.select_parents import _posed_view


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


__all__ = [
    "attach_selected_influence",
    "build_metrics",
    "build_records",
    "capture_render_state",
    "resize_rgb",
    "select_surface_stack",
]
