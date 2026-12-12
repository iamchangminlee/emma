"""Refine color, then color and opacity on the visible surface."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as functional

from emma.rendering.multiview import cached_flame_pose_mesh_state
from emma.algorithms.morphing.surface import visibility
from emma.algorithms.morphing.surface.inputs import (
    FirstSurfaceError,
)
from emma.optimization.settings import FirstSurfaceRecipe


def run_phase(
    *,
    gaussians: Any,
    records: list[dict[str, Any]],
    selected: torch.Tensor,
    initial: dict[str, Any],
    pipeline: Any,
    background: torch.Tensor,
    settings: FirstSurfaceRecipe,
    optimize_opacity: bool,
    base_mesh_state: dict[str, Any],
    total_rgb_pixels: int,
    total_problem_pixels: int,
) -> None:
    from gaussian_renderer import render

    phase = "color and opacity" if optimize_opacity else "color"
    epochs = settings.phase_b_epochs if optimize_opacity else settings.phase_a_epochs
    sh0_lr = settings.phase_b_sh0_lr if optimize_opacity else settings.phase_a_sh0_lr
    features_dc, opacity = gaussians._features_dc, gaussians._opacity
    features_dc.requires_grad_(True)
    opacity.requires_grad_(optimize_opacity)
    groups = [{"params": [features_dc], "lr": sh0_lr}]
    fixed = ~selected
    fixed_color = initial["attributes"]["_features_dc"][fixed]
    initial_opacity = initial["attributes"]["_opacity"]
    if optimize_opacity:
        groups.append({"params": [opacity], "lr": settings.phase_b_opacity_lr})
        fixed_opacity = initial_opacity[fixed]
        max_raw = torch.maximum(
            initial_opacity[selected], torch.logit(opacity.new_tensor(settings.max_opacity)),
        )
    optimizer = torch.optim.Adam(groups)
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        for record in records:
            with cached_flame_pose_mesh_state(
                gaussians,
                record["pose_mesh_state"],
                base_mesh_state,
            ):
                prediction = render(
                    record["camera"], gaussians, pipeline, background
                )["render"].float()
                rgb_pixels = record["rgb_pixels"]
                rgb_numerator = (
                    (prediction - record["target"])
                    .abs()
                    .mean(dim=0)[rgb_pixels]
                    .sum()
                )
                view_loss = settings.rgb_weight * rgb_numerator / total_rgb_pixels
                if optimize_opacity:
                    surface_alpha = visibility.render_contribution_alpha(
                        gaussians,
                        record["camera"],
                        record["surface"],
                        pipeline,
                    )
                    deficit = functional.relu(
                        settings.alpha_floor * record["mesh_alpha"] - surface_alpha
                    )
                    coverage_numerator = deficit[0, record["problem"]].sum()
                    view_loss = (
                        view_loss
                        + settings.coverage_weight
                        * coverage_numerator
                        / total_problem_pixels
                    )
                view_loss.backward()

        if gaussians._features_dc.grad is None:
            raise FirstSurfaceError(f"{phase} produced no SH0 gradient")
        gaussians._features_dc.grad[~selected] = 0
        if not bool(
            torch.isfinite(gaussians._features_dc.grad[selected]).all().item()
        ):
            raise FirstSurfaceError(f"{phase} SH0 gradient is non-finite")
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
        previous_opacity = opacity.detach()[selected] if optimize_opacity else None
        optimizer.step()
        with torch.no_grad():
            features_dc[fixed] = fixed_color
            if optimize_opacity:
                opacity[fixed] = fixed_opacity
                opacity[selected] = torch.minimum(
                    torch.maximum(opacity[selected], previous_opacity), max_raw,
                )
                if bool((opacity[selected] < previous_opacity).any()):
                    raise FirstSurfaceError(f"{phase} opacity decreased in epoch {epoch + 1}")
            else:
                opacity.copy_(initial_opacity)

        print(f"[{phase}] epoch={epoch + 1:03d}/{epochs:03d} views={len(records)}", flush=True)


def resize_rgb(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if image.shape[-2:] == (height, width):
        return image
    return functional.interpolate(
        image.unsqueeze(0),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )[0]


def prepare_surface_views(
    *,
    gaussians: Any,
    items: list,
    pose_states: list,
    base_mesh_state: dict,
    textured_mesh: Any,
    protect_mask: torch.Tensor,
    front_reference: torch.Tensor,
    front_id: int,
    settings: FirstSurfaceRecipe,
    pipeline: Any,
) -> tuple[list[dict[str, Any]], torch.Tensor, int]:
    """Classify target surfaces and select contributors to missing coverage."""
    from local_renderer import Renderer

    mesh_renderer = Renderer()
    xyz = gaussians.get_xyz
    per_camera_mass = xyz.new_zeros((len(items), xyz.shape[0]))
    all_gaussians = torch.ones(xyz.shape[0], device=xyz.device, dtype=torch.bool)
    records = []
    total_problem_pixels = 0
    for camera_number, (item, pose_state) in enumerate(zip(items, pose_states, strict=True)):
        camera = item[1]
        with cached_flame_pose_mesh_state(gaussians, pose_state, base_mesh_state):
            with torch.no_grad():
                mesh_rgb, mesh_alpha, mesh_depth_ndc, face_id, protection = visibility.render_target_mesh(
                    mesh_renderer, textured_mesh, gaussians, camera,
                    protect_mask if camera_number == front_id else None,
                )
                mesh_depth = visibility.ndc_to_camera_depth(mesh_depth_ndc, camera)
                surface = (
                    visibility.classify_gaussian_centers(
                        gaussians,
                        camera,
                        mesh_depth,
                        mesh_alpha,
                        settings.surface_depth_band,
                    )
                )
                surface_alpha = visibility.render_contribution_alpha(
                    gaussians, camera, surface, pipeline
                ).detach()

                foreground = (face_id >= 0) & (
                    mesh_alpha[0] >= settings.mesh_fg_threshold
                )
                depth_boundary = visibility.depth_discontinuity_mask(
                    mesh_depth,
                    foreground,
                    settings.max_local_depth_range,
                )
                stable = (
                    visibility.erode(foreground, settings.boundary_margin)
                    & ~depth_boundary
                )
                deficit = (
                    settings.alpha_floor * mesh_alpha - surface_alpha
                ).clamp_min(0.0)
                problem = stable & (deficit[0] >= settings.min_deficit)

                front_reliable = torch.zeros_like(stable)
                target = mesh_rgb.detach()
                if protection is not None:
                    front_reliable = (
                        protection.mean(dim=0) >= settings.front_reliable_threshold
                    ) & (mesh_alpha[0] >= settings.mesh_fg_threshold)
                    aligned_front = resize_rgb(
                        front_reference,
                        int(mesh_rgb.shape[-2]),
                        int(mesh_rgb.shape[-1]),
                    )
                    target = torch.where(
                        front_reliable.unsqueeze(0), aligned_front, mesh_rgb
                    )

                problem_pixels = int(problem.sum().item())
            total_problem_pixels += problem_pixels
            mass = visibility.contributor_mass(gaussians, camera, pipeline, problem)
            with torch.no_grad():
                total_alpha = visibility.render_contribution_alpha(
                    gaussians, camera, all_gaussians, pipeline,
                )
                surface_mass = mass * surface.to(dtype=mass.dtype)
                per_camera_mass[camera_number] = surface_mass
                pairs = (
                    ("full_scene", mass.sum(), total_alpha[0, problem].sum()),
                    ("current_surface", surface_mass.sum(), surface_alpha[0, problem].sum()),
                )
                for label, jacobian, rendered in pairs:
                    jacobian_mass, rendered_mass = float(jacobian.item()), float(rendered.item())
                    absolute_error = abs(jacobian_mass - rendered_mass)
                    relative_error = absolute_error / max(rendered_mass, 1.0e-8)
                    if not (absolute_error <= settings.mass_epsilon
                            or relative_error <= settings.max_mass_conservation_relative_error):
                        raise FirstSurfaceError(
                            f"{label} mass conservation failed for camera {camera_number:02d}"
                        )
        records.append(dict(
            camera=camera, pose_mesh_state=pose_state, mesh_alpha=mesh_alpha,
            surface=surface, stable=stable, problem=problem, target=target,
        ))

    if total_problem_pixels <= 0:
        raise FirstSurfaceError("no stable target-mesh interior low-alpha pixel was detected")
    aggregate_mass = per_camera_mass.sum(dim=0)
    selected = aggregate_mass > settings.mass_epsilon
    if not bool(selected.any()):
        raise FirstSurfaceError(
            "no current-surface contributor has positive Jacobian mass"
        )
    return records, selected, total_problem_pixels


@torch.no_grad()
def attach_selected_influence(
    *,
    gaussians: Any,
    records: list[dict[str, Any]],
    selected: torch.Tensor,
    base_mesh_state: dict,
    pipeline: Any,
    mass_epsilon: float,
) -> int:
    total = 0
    for record in records:
        with cached_flame_pose_mesh_state(gaussians, record["pose_mesh_state"], base_mesh_state):
            influence = visibility.render_contribution_alpha(
                gaussians,
                record["camera"],
                selected,
                pipeline,
            ).detach()
        rgb_pixels = record.pop("stable") & (influence[0] > mass_epsilon)
        record["rgb_pixels"] = rgb_pixels
        total += int(rgb_pixels.sum().item())
    return total
