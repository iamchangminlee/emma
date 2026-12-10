"""Post-step runtime-mesh-outside actuation for RouteCore.

The numerical function bodies preserve the detached optimizer's exact
operation order.  This module consumes already accumulated responsibility
state; it does not render, sample RNG, assemble losses, or step the optimizer.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import torch

from emma.external.gaussian_avatar import gaussian_avatar_module


GENERAL_UTILS_SHA256 = (
    "97553507caa4f3e6849919d9658b0b0da064e6c8f19142045da79072171ffa51"
)
_general_utils = gaussian_avatar_module(
    "utils.general_utils", sha256=GENERAL_UTILS_SHA256
)
inverse_sigmoid = _general_utils.inverse_sigmoid


class RuntimeMeshResponsibilityState(TypedDict, total=False):
    """Renderer-produced state consumed read-only by outside actuation."""

    outside_mass: torch.Tensor
    inside_mass: torch.Tensor
    outside_view_mass_max: torch.Tensor
    outside_view_ratio_max: torch.Tensor
    disconnected_mass: torch.Tensor

def runtime_mesh_outside_evidence(state, count, use_view_max):
    """Combine aggregate and worst-view outside evidence per Gaussian."""
    outside_sum = state["outside_mass"][:count].detach()
    inside_sum = state["inside_mass"][:count].detach()
    aggregate_ratio = outside_sum / (outside_sum + inside_sum).clamp_min(1e-8)
    view_mass = state.get("outside_view_mass_max")
    view_ratio = state.get("outside_view_ratio_max")
    if (
        not bool(use_view_max)
        or view_mass is None
        or view_ratio is None
    ):
        return outside_sum, aggregate_ratio
    return (
        torch.maximum(outside_sum, view_mass[:count].detach()),
        torch.maximum(aggregate_ratio, view_ratio[:count].detach()),
    )


@torch.no_grad()
def zero_gaussian_optimizer_state_for_indices(gaussians, param_name, idx):
    if gaussians.optimizer is None or idx is None or idx.numel() == 0:
        return
    for group in gaussians.optimizer.param_groups:
        if group.get("name") == param_name:
            state = gaussians.optimizer.state.get(group["params"][0], None)
            if state is not None:
                for k in ("exp_avg", "exp_avg_sq"):
                    if k in state and torch.is_tensor(state[k]):
                        state[k][idx] = 0
            break


@torch.no_grad()
def apply_runtime_mesh_outside_geometry_contraction(gaussians, state, args, iteration):
    """Contract only geometry for repeatedly outside splats, including src_pres.

    Source-preserved appearance, opacity, and rotation stay untouched. Local XYZ
    is pulled toward its bound face and scale is reduced until the rendered
    footprint no longer falls outside the target mesh.
    """
    interval = int(getattr(args, "runtime_mesh_outside_geometry_interval", 0))
    if state is None or interval <= 0 or int(iteration) % interval != 0:
        return None
    cache = getattr(gaussians, "_per_gaussian_route_gradient_cache", None)
    if cache is None:
        return None
    n = min(
        int(gaussians._xyz.shape[0]),
        int(state["outside_mass"].shape[0]),
        int(cache["src_pres"].shape[0]),
    )
    if n <= 0:
        return None

    disconnected_only = bool(getattr(args, "runtime_mesh_disconnected_only", False))
    outside_mass, ratio = runtime_mesh_outside_evidence(
        state,
        n,
        False if disconnected_only else bool(
            getattr(args, "runtime_mesh_outside_geometry_use_view_max", False)
        ),
    )
    ratio_floor = float(getattr(args, "runtime_mesh_outside_geometry_ratio_floor", 0.90))
    mass_floor = float(getattr(args, "runtime_mesh_outside_mass_floor", 0.05))
    src_pres_max = float(getattr(args, "runtime_mesh_outside_geometry_src_pres_max", 1.0))
    selected = (
        torch.zeros((n,), device=outside_mass.device, dtype=torch.bool)
        if disconnected_only
        else (
            (outside_mass >= mass_floor)
            & (ratio >= ratio_floor)
            & (cache["src_pres"][:n].to(outside_mass) <= src_pres_max)
        )
    )
    indices = torch.nonzero(selected, as_tuple=False).squeeze(-1)

    xyz_blend = float(np.clip(getattr(args, "runtime_mesh_outside_geometry_xyz_blend", 0.0), 0.0, 1.0))
    scale_decay = float(np.clip(getattr(args, "runtime_mesh_outside_geometry_scale_decay", 1.0), 1e-4, 1.0))
    # Outside ratio is the fraction of this splat's rendered responsibility
    # that violates the target mesh. Use it directly as contraction strength;
    # the selection floor only decides whether the action is active.
    scale_purity = ratio[indices].clamp(0.0, 1.0)
    xyz_ratio_floor = float(getattr(args, "runtime_mesh_outside_geometry_xyz_ratio_floor", 0.90))
    xyz_purity = ((ratio[indices] - xyz_ratio_floor) / max(1.0 - xyz_ratio_floor, 1e-6)).clamp(0.0, 1.0)
    pure_indices = indices[ratio[indices] >= xyz_ratio_floor]
    # Persistently stop the ordinary route gradients from undoing the runtime
    # action between detector intervals. Partial boundary splats may still move,
    # but cannot expand; pure-outside splats are moved only by contraction.
    cache["scale_expand"][indices] = 0.0
    cache["scale_shrink"][indices] = 1.0
    if pure_indices.numel() > 0:
        cache["geo"][pure_indices] = 0.0
    xyz_before = gaussians._xyz.data[indices].float().norm(dim=1)
    if xyz_blend > 0.0:
        blend = (xyz_blend * xyz_purity).to(device=gaussians._xyz.device, dtype=gaussians._xyz.dtype).unsqueeze(1)
        gaussians._xyz.data[indices] = gaussians._xyz.data[indices] * (1.0 - blend)
        zero_gaussian_optimizer_state_for_indices(gaussians, "xyz", indices)
    if scale_decay < 1.0:
        decay = 1.0 - (1.0 - scale_decay) * scale_purity
        delta = decay.clamp_min(1e-6).log().to(gaussians._scaling).unsqueeze(1)
        gaussians._scaling.data[indices] = gaussians._scaling.data[indices] + delta
        zero_gaussian_optimizer_state_for_indices(gaussians, "scaling", indices)
    xyz_after = gaussians._xyz.data[indices].float().norm(dim=1)
    fallback_count = 0
    disconnected_count = 0
    fallback_scale_max = float(getattr(args, "runtime_mesh_outside_geometry_fallback_scale_max", 0.0))
    fallback_ratio_floor = float(
        getattr(args, "runtime_mesh_outside_geometry_fallback_ratio_floor", xyz_ratio_floor)
    )
    fallback_start_iter = int(getattr(args, "runtime_mesh_outside_geometry_fallback_start_iter", 0))
    fallback_src_pres_max = float(
        getattr(args, "runtime_mesh_outside_geometry_fallback_src_pres_max", 0.25)
    )
    fallback_force_ratio_floor = float(
        getattr(args, "runtime_mesh_outside_geometry_fallback_force_ratio_floor", 0.90)
    )
    fallback = torch.empty((0,), device=indices.device, dtype=torch.long)
    if int(iteration) >= fallback_start_iter:
        # Worst-view evidence is intentionally geometry-only. Reusing it for
        # opacity capping exposes hidden source layers when a valid surface
        # splat crosses the silhouette in just one camera. Opacity fallback
        # therefore requires aggregate evidence or a disconnected component.
        if not disconnected_only:
            fallback_mass, fallback_ratio = runtime_mesh_outside_evidence(state, n, False)
            fallback_indices = torch.nonzero(
                (fallback_mass >= mass_floor)
                & (fallback_ratio >= fallback_ratio_floor)
                & (cache["src_pres"][:n].to(fallback_mass) <= fallback_src_pres_max),
                as_tuple=False,
            ).squeeze(-1)
            if fallback_indices.numel() > 0:
                world_scale = gaussians.get_scaling.detach().amax(dim=1)[:n]
                tiny = (
                    world_scale[fallback_indices] <= fallback_scale_max
                    if fallback_scale_max > 0.0
                    else torch.zeros_like(fallback_indices, dtype=torch.bool)
                )
                still_pure = fallback_ratio[fallback_indices] >= fallback_force_ratio_floor
                fallback = fallback_indices[tiny | still_pure]

        disconnected_mass = state.get("disconnected_mass")
        if disconnected_mass is not None:
            disconnected_src_pres_max = float(
                getattr(args, "runtime_mesh_disconnected_src_pres_max", -1.0)
            )
            if disconnected_src_pres_max < 0.0:
                disconnected_src_pres_max = fallback_src_pres_max
            disconnected = torch.nonzero(
                (disconnected_mass[:n] >= mass_floor)
                & (cache["src_pres"][:n].to(outside_mass) <= disconnected_src_pres_max),
                as_tuple=False,
            ).squeeze(-1)
            disconnected_count = int(disconnected.numel())
            if disconnected.numel() > 0:
                fallback = torch.unique(torch.cat((fallback, disconnected), dim=0))

        if fallback.numel() > 0:
            fallback_cap = float(np.clip(
                getattr(args, "runtime_mesh_outside_geometry_fallback_opacity_cap", 0.03),
                1e-5, 1.0 - 1e-5,
            ))
            capped = torch.minimum(
                torch.sigmoid(gaussians._opacity.data[fallback, 0]),
                torch.full_like(gaussians._opacity.data[fallback, 0], fallback_cap),
            )
            gaussians._opacity.data[fallback, 0] = inverse_sigmoid(capped.clamp(1e-6, 1.0 - 1e-6))
            zero_gaussian_optimizer_state_for_indices(gaussians, "opacity", fallback)
            fallback_count = int(fallback.numel())
    return {
        "count": int(indices.numel()),
        "mean_ratio": float(ratio[indices].mean().item()) if indices.numel() else 0.0,
        "mean_xyz_before": float(xyz_before.mean().item()) if indices.numel() else 0.0,
        "mean_xyz_after": float(xyz_after.mean().item()) if indices.numel() else 0.0,
        "src_pres_count": int((cache["src_pres"][:n].to(outside_mass)[indices] >= 0.5).sum().item()),
        "fallback_count": fallback_count,
        "disconnected_count": disconnected_count,
    }


__all__ = [
    "RuntimeMeshResponsibilityState",
    "apply_runtime_mesh_outside_geometry_contraction",
    "inverse_sigmoid",
    "runtime_mesh_outside_evidence",
    "zero_gaussian_optimizer_state_for_indices",
]
