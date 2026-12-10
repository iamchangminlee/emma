"""Two-phase A20/B20 optimization loop for first-surface refinement."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as functional

from emma.algorithms.morphing.surface.inputs import FirstSurfaceError
from emma.algorithms.morphing.surface.invariants import freeze_validation_state
from emma.algorithms.morphing.surface.pose_cache import cached_flame_pose_mesh_state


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


__all__ = [
    "configure_trainable_state",
    "project_trainable_state",
    "run_phase",
    "write_history",
]
