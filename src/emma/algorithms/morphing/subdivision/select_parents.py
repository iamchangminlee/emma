"""Select parents where the target disagrees with the avatar across several views."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as functional

from emma.optimization.settings import ParentSelectorRecipe
from emma.algorithms.morphing.routes.materialize import load_scalar_map
from emma.rendering.multiview import posed_view, visible_target


class ParentSelectorError(RuntimeError):
    """Raised when selector inputs or the resulting scientific state are invalid."""


def local_energy(image: torch.Tensor, sobel: torch.Tensor) -> torch.Tensor:
    gray = image.float().mean(dim=0, keepdim=True).unsqueeze(0)
    dx = functional.conv2d(gray, sobel, padding=1)
    dy = functional.conv2d(gray, sobel.transpose(-1, -2), padding=1)
    gradient = torch.sqrt(dx.square() + dy.square() + 1.0e-12)
    return torch.sqrt(functional.avg_pool2d(
        gradient.square(), 9, stride=1, padding=4,
    ) + 1.0e-12)[0, 0]


def normalize_layers(value: torch.Tensor) -> torch.Tensor:
    value = value.detach()
    while value.ndim > 3:
        value = value[0]
    if value.ndim == 2:
        value = value.unsqueeze(0)
    return value


def scatter_view_stats(
    ids: torch.Tensor,
    weights: torch.Tensor,
    target: torch.Tensor,
    residual: torch.Tensor,
    detail_gap: torch.Tensor,
    signal: torch.Tensor,
    valid_pixels: torch.Tensor,
    count: int,
    min_weight: float,
) -> dict[str, torch.Tensor]:
    """Attribute per-pixel evidence to the recorded raster contributors."""

    device = target.device
    output = {
        name: (
            torch.zeros((count, 3), device=device)
            if name in ("target", "target_sq")
            else torch.zeros(count, device=device)
        )
        for name in ("mass", "residual", "detail", "signal", "target", "target_sq")
    }
    for layer in range(int(ids.shape[0])):
        layer_ids = ids[layer]
        layer_weights = weights[layer]
        valid = (
            valid_pixels
            & (layer_ids >= 0)
            & (layer_ids < count)
            & (layer_weights >= min_weight)
        )
        if not bool(valid.any()):
            continue
        index = layer_ids[valid]
        mass = layer_weights[valid]
        target_values = target[:, valid].T
        output["mass"].scatter_add_(0, index, mass)
        output["residual"].scatter_add_(0, index, residual[valid] * mass)
        output["detail"].scatter_add_(0, index, detail_gap[valid] * mass)
        output["signal"].scatter_add_(0, index, signal[valid] * mass)
        output["target"].index_add_(0, index, target_values * mass[:, None])
        output["target_sq"].index_add_(
            0, index, target_values.square() * mass[:, None]
        )
    return output


def select_parent_indices(
    *,
    src_pres: torch.Tensor,
    tgt_app: torch.Tensor,
    totals: dict[str, torch.Tensor],
    mean_radius: torch.Tensor,
    seen_views: torch.Tensor,
    hit_views: torch.Tensor,
    parameters: ParentSelectorRecipe,
) -> torch.Tensor:
    """Require persistent disagreement, visible detail and enough projected area."""

    if not math.isfinite(parameters.min_mean_radius) or parameters.min_mean_radius < 0:
        raise ParentSelectorError("min_mean_radius must be finite and non-negative")
    mass = totals["mass"].clamp_min(1.0e-8)
    mean_residual = totals["residual"] / mass
    mean_detail_gap = totals["detail"] / mass
    target_mean = totals["target"] / mass[:, None]
    target_rgb_std = (
        totals["target_sq"] / mass[:, None] - target_mean.square()
    ).clamp_min(0).sqrt().mean(dim=1)
    persistence = hit_views / seen_views.clamp_min(1)
    common_eligible = (
        (src_pres < parameters.src_pres_threshold)
        & (tgt_app >= parameters.tgt_app_threshold)
        & (totals["mass"] >= parameters.min_responsibility_mass)
        & torch.isfinite(target_rgb_std)
    )
    selected_mask = (
        common_eligible
        & (seen_views >= parameters.min_seen_views)
        & (hit_views >= parameters.min_hit_views)
        & (persistence >= parameters.min_persistence)
        & (mean_radius >= parameters.min_mean_radius)
        & (mean_residual >= parameters.min_mean_residual)
        & (mean_detail_gap >= parameters.min_mean_detail_gap)
        & (totals["signal"] >= parameters.min_persistent_signal_mass)
        & (target_rgb_std >= parameters.min_target_rgb_std)
    )
    return torch.nonzero(selected_mask, as_tuple=False).squeeze(-1)


@torch.no_grad()
def select_parents(
    gaussians, views, timestep, pipeline, background, mesh_path, route_dir,
    selector, thresholds,
):
    """Return parents, projected radii, and the visible targets for their children."""
    from gaussian_renderer import render
    from local_renderer import Renderer
    from optimization_full_gs_confidence_canonical_mvc import canonical_mvc_load_textured_obj

    device = gaussians._xyz.device
    gaussian_count = int(gaussians._xyz.shape[0])
    src_pres, tgt_app = (
        torch.from_numpy(load_scalar_map(
            Path(route_dir) / f"gaussian_{name}.npy", gaussian_count,
        ).clip(0, 1)).to(device)
        for name in ("src_pres", "tgt_app")
    )
    textured_mesh = canonical_mvc_load_textured_obj(str(mesh_path), device=device)
    mesh_renderer = Renderer()
    sobel = torch.tensor(
        [[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
        device=device, dtype=torch.float32,
    ).view(1, 1, 3, 3) / 8.0
    records = []

    totals = {
        name: (
            torch.zeros((gaussian_count, 3), device=device)
            if name in ("target", "target_sq")
            else torch.zeros(gaussian_count, device=device)
        )
        for name in ("mass", "residual", "detail", "signal", "target", "target_sq")
    }
    seen_views = torch.zeros(gaussian_count, device=device)
    hit_views = torch.zeros(gaussian_count, device=device)
    radius_sum = torch.zeros(gaussian_count, device=device)
    radius_views = torch.zeros(gaussian_count, device=device)

    for _, camera, _, pose, _ in views:
        with posed_view(gaussians, timestep, pose):
            package = render(camera, gaussians, pipeline, background)
            base = package["render"].detach().float().clamp(0, 1)
            target, valid = visible_target(
                gaussians, camera, pipeline, mesh_renderer, textured_mesh, thresholds
            )
        records.append(dict(view=camera, pose=pose, target=target, valid=valid))
        residual = (base - target).abs().mean(dim=0)
        detail_gap = (
            local_energy(target, sobel)
            - local_energy(base, sobel)
        ).clamp_min(0)
        signal = (
            (residual / 0.06).clamp(0, 1)
            * (detail_gap / 0.025).clamp(0, 1)
            * valid.float()
        )
        ids = normalize_layers(package["gs_render_id"]).long()
        weights = normalize_layers(package["gs_render_alphaT"]).float().clamp_min(0)
        view_stats = scatter_view_stats(
            ids,
            weights,
            target,
            residual,
            detail_gap,
            signal,
            valid,
            gaussian_count,
            thresholds.min_layer_weight,
        )
        for key in totals:
            totals[key] += view_stats[key]
        visible = view_stats["mass"] >= (
            selector.min_responsibility_mass / max(len(views), 1)
        )
        view_mean_signal = view_stats["signal"] / view_stats["mass"].clamp_min(
            1.0e-8
        )
        seen_views += visible.float()
        hit_views += (
            visible & (view_mean_signal >= 0.15)
        ).float()
        radii = package["radii"].detach().float().reshape(-1)[:gaussian_count]
        radius_visible = radii > 0
        radius_sum += torch.where(
            radius_visible, radii, torch.zeros_like(radii)
        )
        radius_views += radius_visible.float()

    mean_radius = radius_sum / radius_views.clamp_min(1)
    selected = select_parent_indices(
        src_pres=src_pres, tgt_app=tgt_app, totals=totals, mean_radius=mean_radius,
        seen_views=seen_views, hit_views=hit_views, parameters=selector,
    )
    return selected.cpu().numpy(), mean_radius.cpu().numpy(), records
