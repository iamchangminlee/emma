"""Mesh supervision and Gaussian responsibilities."""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import torch

from emma.algorithms.morphing.objectives.multiview.masks import (
    canonical_mvc_target_tensor,
)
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


def init_runtime_mesh_responsibility(gaussians, args, iteration):
    outside_weight = float(getattr(args, "runtime_mesh_outside_opacity_weight", 0.0))
    color_weight = float(getattr(args, "selective_app_split_consensus_weight", 0.0))
    hard_cap_interval = int(getattr(args, "runtime_mesh_outside_hard_cap_interval", 0))
    geometry_interval = int(getattr(args, "runtime_mesh_outside_geometry_interval", 0))
    if outside_weight <= 0.0 and color_weight <= 0.0 and hard_cap_interval <= 0 and geometry_interval <= 0:
        return None
    n = int(gaussians._xyz.shape[0])
    device = gaussians._xyz.device
    return {
        "outside_mass": torch.zeros(n, device=device, dtype=torch.float32),
        "inside_mass": torch.zeros(n, device=device, dtype=torch.float32),
        "outside_view_mass_max": torch.zeros(n, device=device, dtype=torch.float32),
        "outside_view_ratio_max": torch.zeros(n, device=device, dtype=torch.float32),
        "target_rgb_sum": torch.zeros((n, 3), device=device, dtype=torch.float32),
        "target_rgb_weight": torch.zeros(n, device=device, dtype=torch.float32),
        "disconnected_mass": torch.zeros(n, device=device, dtype=torch.float32),
        "collect_disconnected": (
            float(getattr(args, "runtime_mesh_disconnected_alpha_threshold", 0.0)) > 0.0
            and geometry_interval > 0
            and int(iteration) % geometry_interval == 0
        ),
    }


@torch.no_grad()
def accumulate_runtime_mesh_responsibility(pkg, target, ref, state, args):
    if state is None or pkg is None or "gs_render_id" not in pkg or "gs_render_alphaT" not in pkg:
        return
    mesh_rgb = canonical_mvc_target_tensor(target, "mesh_rgb", ref, mode="bilinear")
    mesh_alpha = canonical_mvc_target_tensor(target, "mesh_alpha", ref, mode="bilinear")
    if mesh_rgb is None or mesh_alpha is None:
        return
    ids = torch.nan_to_num(pkg["gs_render_id"].detach().float(), nan=-1.0).long()
    weights = pkg["gs_render_alphaT"].detach().float().clamp_min(0.0)
    while ids.dim() > 3:
        ids = ids[0]
    while weights.dim() > 3:
        weights = weights[0]
    if ids.dim() == 2:
        ids = ids.unsqueeze(0)
        weights = weights.unsqueeze(0)
    layers = min(int(getattr(args, "runtime_mesh_responsibility_top_layers", 10)), int(ids.shape[0]))
    ids = ids[:layers]
    weights = weights[:layers]
    n = int(state["outside_mass"].shape[0])
    valid = (
        (ids >= 0)
        & (ids < n)
        & (weights >= float(getattr(args, "runtime_mesh_responsibility_min_layer_weight", 0.001)))
    )
    threshold = float(getattr(args, "runtime_mesh_responsibility_alpha_threshold", 0.5))
    inside = mesh_alpha.squeeze(0) >= threshold
    outside = ~inside

    def scatter_mass(pixel_mask, output):
        selected = valid & pixel_mask.unsqueeze(0)
        if selected.any():
            output.scatter_add_(0, ids[selected], weights[selected])

    view_outside = torch.zeros_like(state["outside_mass"])
    view_inside = torch.zeros_like(state["inside_mass"])
    scatter_mass(outside, view_outside)
    scatter_mass(inside, view_inside)
    state["outside_mass"].add_(view_outside)
    state["inside_mass"].add_(view_inside)
    view_ratio = view_outside / (view_outside + view_inside).clamp_min(1e-8)
    state["outside_view_mass_max"] = torch.maximum(
        state["outside_view_mass_max"], view_outside
    )
    state["outside_view_ratio_max"] = torch.maximum(
        state["outside_view_ratio_max"], view_ratio
    )

    if bool(state.get("collect_disconnected", False)):
        import cv2

        alpha_threshold = float(getattr(args, "runtime_mesh_disconnected_alpha_threshold", 0.08))
        foreground_np = (
            weights.sum(dim=0).clamp(0.0, 1.0) >= alpha_threshold
        ).detach().cpu().numpy().astype(np.uint8)
        _component_count, component_labels = cv2.connectedComponents(
            foreground_np, connectivity=8
        )
        inside_np = inside.detach().cpu().numpy()
        supported_labels = np.unique(component_labels[inside_np & (component_labels > 0)])
        disconnected_np = (
            (component_labels > 0)
            & (~np.isin(component_labels, supported_labels))
        )
        disconnected = torch.from_numpy(disconnected_np).to(device=inside.device)
        scatter_mass(disconnected, state["disconnected_mass"])

    selected = valid & inside.unsqueeze(0)
    if selected.any():
        selected_ids = ids[selected]
        selected_weights = weights[selected]
        state["target_rgb_weight"].scatter_add_(0, selected_ids, selected_weights)
        for channel in range(3):
            values = mesh_rgb[channel].unsqueeze(0).expand_as(weights)[selected]
            state["target_rgb_sum"][:, channel].scatter_add_(
                0, selected_ids, selected_weights * values
            )
