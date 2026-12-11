"""Select adaptive-subdivision parents from persistent multi-view conflict.

This module is the EMMA implementation of the selection-only path used
by the paper recipe.  It deliberately does not contain topology
mutation or optimization code: those are separate scientific stages.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import torch
from emma.rendering.multiview import load_views
import torch.nn.functional as functional


class ParentSelectorError(RuntimeError):
    """Raised when selector inputs or the resulting scientific state are invalid."""


@dataclass(frozen=True)
class ParentSelectorParameters:
    """Frozen thresholds for the approved persistent selector."""

    children_per_parent: int = 64
    min_seen_views: int = 4
    min_hit_views: int = 3
    min_persistence: float = 0.25
    min_mean_radius: float = 20.0
    min_child_footprint_px: float = 0.0
    min_mean_residual: float = 0.035
    min_mean_detail_gap: float = 0.003
    min_persistent_signal_mass: float = 0.0
    min_target_rgb_std: float = 0.060
    min_responsibility_mass: float = 5.0
    src_pres_threshold: float = 0.50
    tgt_app_threshold: float = 0.50
    safety_max_parents: int = 512
    parent_overflow_policy: str = "error"

    @property
    def effective_min_mean_radius(self) -> float:
        if not math.isfinite(self.min_mean_radius) or self.min_mean_radius < 0:
            raise ParentSelectorError("min_mean_radius must be finite and non-negative")
        if (
            not math.isfinite(self.min_child_footprint_px)
            or self.min_child_footprint_px < 0
        ):
            raise ParentSelectorError(
                "min_child_footprint_px must be finite and non-negative"
            )
        return max(
            self.min_mean_radius,
            self.min_child_footprint_px
            * math.sqrt(max(int(self.children_per_parent), 1)),
        )


def gradient_magnitude(image: torch.Tensor) -> torch.Tensor:
    """Return the frozen grayscale Sobel magnitude used by local detail energy."""

    gray = image.float().mean(dim=0, keepdim=True).unsqueeze(0)
    sobel_x = torch.tensor(
        ((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0)),
        device=image.device,
    ).view(1, 1, 3, 3) / 8.0
    sobel_y = sobel_x.transpose(-1, -2)
    dx = functional.conv2d(gray, sobel_x, padding=1)
    dy = functional.conv2d(gray, sobel_y, padding=1)
    return torch.sqrt(dx.square() + dy.square() + 1.0e-12).squeeze(0)


def local_energy(image: torch.Tensor, kernel: int) -> torch.Tensor:
    gradient = gradient_magnitude(image)
    return torch.sqrt(
        functional.avg_pool2d(
            gradient.square()[None], kernel, stride=1, padding=kernel // 2
        )
        + 1.0e-12
    )[0, 0]


def erode_foreground(mask: torch.Tensor, margin: int) -> torch.Tensor:
    if margin <= 0:
        return mask
    near_background = functional.max_pool2d(
        (~mask).float()[None, None],
        kernel_size=2 * margin + 1,
        stride=1,
        padding=margin,
    )[0, 0] > 0
    return mask & ~near_background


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


def metric_quantiles(
    values: torch.Tensor, mask: torch.Tensor
) -> dict[str, float]:
    selected = values[mask & torch.isfinite(values)]
    if selected.numel() == 0:
        return {
            "min": 0.0,
            "q25": 0.0,
            "median": 0.0,
            "q75": 0.0,
            "max": 0.0,
        }
    quantiles = torch.quantile(
        selected.float(),
        torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=selected.device),
    )
    return dict(
        zip(
            ("min", "q25", "median", "q75", "max"),
            (float(value) for value in quantiles),
        )
    )


def select_parent_indices(
    *,
    src_pres: torch.Tensor,
    tgt_app: torch.Tensor,
    totals_mass: torch.Tensor,
    totals_signal: torch.Tensor,
    mean_residual: torch.Tensor,
    mean_detail_gap: torch.Tensor,
    target_rgb_std: torch.Tensor,
    persistence: torch.Tensor,
    mean_radius: torch.Tensor,
    seen_views: torch.Tensor,
    hit_views: torch.Tensor,
    parameters: ParentSelectorParameters,
) -> torch.Tensor:
    """Apply the approved absolute persistent-conflict selection rule."""

    count = int(src_pres.numel())
    tensors = (
        tgt_app,
        totals_mass,
        totals_signal,
        mean_residual,
        mean_detail_gap,
        target_rgb_std,
        persistence,
        mean_radius,
        seen_views,
        hit_views,
    )
    if any(int(value.numel()) != count for value in tensors):
        raise ParentSelectorError("selector metric cardinality mismatch")
    common_eligible = (
        (src_pres < parameters.src_pres_threshold)
        & (tgt_app >= parameters.tgt_app_threshold)
        & (totals_mass >= parameters.min_responsibility_mass)
        & torch.isfinite(target_rgb_std)
    )
    selected_mask = (
        common_eligible
        & (seen_views >= parameters.min_seen_views)
        & (hit_views >= parameters.min_hit_views)
        & (persistence >= parameters.min_persistence)
        & (mean_radius >= parameters.effective_min_mean_radius)
        & (mean_residual >= parameters.min_mean_residual)
        & (mean_detail_gap >= parameters.min_mean_detail_gap)
        & (totals_signal >= parameters.min_persistent_signal_mass)
        & (target_rgb_std >= parameters.min_target_rgb_std)
    )
    selected = torch.nonzero(selected_mask, as_tuple=False).squeeze(-1)
    if parameters.parent_overflow_policy != "allow":
        raise ParentSelectorError("expected the paper's unrestricted parent selection")
    return selected


def _load_route(route_dir: Path, name: str, count: int, device: torch.device) -> torch.Tensor:
    path = route_dir / f"gaussian_{name}.npy"
    values = np.load(path, allow_pickle=False).astype(np.float32).reshape(-1)
    if values.size != count:
        raise ParentSelectorError(
            f"route {path} has N={values.size}, checkpoint has N={count}"
        )
    return torch.from_numpy(np.clip(values, 0.0, 1.0)).to(device)


def _camera_id(name: str, fallback: int) -> int:
    match = re.search(r"ga_cam_(\d+)", str(name))
    return int(match.group(1)) if match else fallback


@contextmanager
def _posed_view(
    gaussians: Any, timestep: int, pose: Any
) -> Iterator[None]:
    from optimization_full_gs_confidence_canonical_mvc import (
        apply_view_flame_pose,
        restore_flame_pose,
        snapshot_flame_pose,
    )

    snapshot = snapshot_flame_pose(gaussians, timestep) if pose is not None else None
    if pose is not None:
        apply_view_flame_pose(gaussians, timestep, pose)
    try:
        yield
    finally:
        if snapshot is not None:
            restore_flame_pose(gaussians, timestep, snapshot)


@torch.no_grad()
def _render_target_mesh(
    renderer: Any, textured_mesh: Any, gaussians: Any, camera: Any
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from optimization_full_gs_confidence_canonical_mvc import (
        CanonicalMVCTexturedMesh,
    )

    vertices = gaussians.verts
    if vertices.ndim == 3:
        vertices = vertices[0]
    render_mesh = CanonicalMVCTexturedMesh(
        v=vertices,
        f=textured_mesh.f,
        vt=textured_mesh.vt,
        ft=textured_mesh.ft,
        albedo=textured_mesh.albedo,
    ).auto_normal()
    height, width = int(camera.image_height), int(camera.image_width)
    render_h = ((height + 7) // 8) * 8
    render_w = ((width + 7) // 8) * 8
    mvp = camera.full_proj_transform.T[None].to(
        device=vertices.device, dtype=torch.float32
    )
    package = renderer(
        render_mesh,
        mvp,
        h=render_h,
        w=render_w,
        spp=1,
        bg_color=torch.ones(3, device=vertices.device),
        shading_mode="albedo",
    )
    rgb = (
        package["image"][:, :height, :width]
        .permute(0, 3, 1, 2)[0]
        .clamp(0, 1)
    )
    alpha = (
        package["alpha"][:, :height, :width]
        .permute(0, 3, 1, 2)[0]
        .clamp(0, 1)
    )
    face_id = package["pix_to_face"][:, :height, :width][0].long() - 1
    return rgb, alpha, face_id


def build_parent_selection(arguments: argparse.Namespace) -> None:
    """Render the 17 training views and publish selection-only artifacts."""

    from gaussian_renderer import render
    from local_renderer import Renderer as TexturedMeshRenderer
    from optimization_full_gs_confidence_canonical_mvc import (
        canonical_mvc_load_textured_obj,
        render_gaussian_alpha_map,
    )

    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    gaussians, multiview_items, selected_timestep = load_views(arguments)
    device = gaussians._xyz.device
    gaussian_count = int(gaussians._xyz.shape[0])
    route_dir = Path(arguments.route_dir)
    src_pres = _load_route(route_dir, "src_pres", gaussian_count, device)
    tgt_app = _load_route(route_dir, "tgt_app", gaussian_count, device)
    textured_mesh = canonical_mvc_load_textured_obj(
        arguments.textured_mesh_obj, device=device
    )
    textured_mesh.auto_normal()
    mesh_renderer = TexturedMeshRenderer()
    pipeline = SimpleNamespace(
        debug=False, compute_cov3D_python=False, convert_SHs_python=False
    )
    background = torch.ones(3, device=device)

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
    camera_ids: list[int] = []

    for view_index, (name, camera, _gt, pose, _confidence) in enumerate(
        multiview_items
    ):
        camera_ids.append(
            int(arguments.front_id)
            if name.startswith("extra_front_")
            else _camera_id(name, view_index)
        )
        with _posed_view(gaussians, selected_timestep, pose):
            package = render(camera, gaussians, pipeline, background)
            base = package["render"].detach().float().clamp(0, 1)
            current_alpha = (
                render_gaussian_alpha_map(gaussians, camera, pipeline)
                .detach()
                .float()
                .clamp(0, 1)
            )
            target, target_alpha, _face_id = _render_target_mesh(
                mesh_renderer, textured_mesh, gaussians, camera
            )
        valid = erode_foreground(
            (target_alpha[0] >= arguments.mesh_fg_threshold)
            & (current_alpha[0] >= arguments.current_alpha_threshold),
            arguments.boundary_margin,
        )
        residual = (base - target).abs().mean(dim=0)
        detail_gap = (
            local_energy(target, arguments.detail_kernel)
            - local_energy(base, arguments.detail_kernel)
        ).clamp_min(0)
        signal = (
            (residual / arguments.residual_scale).clamp(0, 1)
            * (detail_gap / arguments.detail_scale).clamp(0, 1)
            * valid.float()
        )
        ids = normalize_layers(package["gs_render_id"]).long()
        weights = normalize_layers(package["gs_render_alphaT"]).float().clamp_min(0)
        if arguments.selection_layers > 0:
            ids = ids[: arguments.selection_layers]
            weights = weights[: arguments.selection_layers]
        view_stats = scatter_view_stats(
            ids,
            weights,
            target,
            residual,
            detail_gap,
            signal,
            valid,
            gaussian_count,
            arguments.min_layer_weight,
        )
        for key in totals:
            totals[key] += view_stats[key]
        visible = view_stats["mass"] >= (
            arguments.min_responsibility_mass / max(len(multiview_items), 1)
        )
        view_mean_signal = view_stats["signal"] / view_stats["mass"].clamp_min(
            1.0e-8
        )
        seen_views += visible.float()
        hit_views += (
            visible & (view_mean_signal >= arguments.view_hit_signal)
        ).float()
        radii = package["radii"].detach().float().reshape(-1)[:gaussian_count]
        radius_visible = radii > 0
        radius_sum += torch.where(
            radius_visible, radii, torch.zeros_like(radii)
        )
        radius_views += radius_visible.float()

    mass = totals["mass"].clamp_min(1.0e-8)
    mean_residual = totals["residual"] / mass
    mean_detail = totals["detail"] / mass
    target_mean = totals["target"] / mass[:, None]
    target_variance = (
        totals["target_sq"] / mass[:, None] - target_mean.square()
    ).clamp_min(0)
    target_rgb_std = target_variance.sqrt().mean(dim=1)
    persistence = hit_views / seen_views.clamp_min(1)
    mean_radius = radius_sum / radius_views.clamp_min(1)

    parameters = ParentSelectorParameters(
        children_per_parent=arguments.children_per_parent,
        min_seen_views=arguments.min_seen_views,
        min_hit_views=arguments.min_hit_views,
        min_persistence=arguments.min_persistence,
        min_mean_radius=arguments.min_mean_radius,
        min_child_footprint_px=arguments.min_child_footprint_px,
        min_mean_residual=arguments.min_mean_residual,
        min_mean_detail_gap=arguments.min_mean_detail_gap,
        min_persistent_signal_mass=arguments.min_persistent_signal_mass,
        min_target_rgb_std=arguments.min_target_rgb_std,
        min_responsibility_mass=arguments.min_responsibility_mass,
        src_pres_threshold=arguments.src_pres_threshold,
        tgt_app_threshold=arguments.tgt_app_threshold,
        safety_max_parents=arguments.safety_max_parents,
        parent_overflow_policy=arguments.parent_overflow_policy,
    )
    selected = select_parent_indices(
        src_pres=src_pres,
        tgt_app=tgt_app,
        totals_mass=totals["mass"],
        totals_signal=totals["signal"],
        mean_residual=mean_residual,
        mean_detail_gap=mean_detail,
        target_rgb_std=target_rgb_std,
        persistence=persistence,
        mean_radius=mean_radius,
        seen_views=seen_views,
        hit_views=hit_views,
        parameters=parameters,
    )
    np.save(output_dir / "selected_parent_indices.npy", selected.cpu().numpy(), allow_pickle=False)
    np.save(output_dir / "mean_radius.npy", mean_radius.detach().cpu().numpy().astype(np.float32))
