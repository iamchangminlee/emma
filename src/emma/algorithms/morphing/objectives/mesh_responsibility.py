"""Qualified runtime mesh responsibility state initialization and accumulation."""

from __future__ import annotations

import numpy as np
import torch

from emma.algorithms.morphing.objectives.multiview.tensor_ops import canonical_mvc_target_tensor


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


__all__ = [
    "accumulate_runtime_mesh_responsibility",
    "init_runtime_mesh_responsibility",
]
