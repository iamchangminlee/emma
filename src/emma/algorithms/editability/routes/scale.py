"""Build scale-specific Gaussian routes from multi-view coverage deficits."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as functional

from emma.rendering.multiview import load_views


class ScaleRoutesError(RuntimeError):
    """Raised when scale-route inputs or rendered coverage are invalid."""


def _load_scalar(path: Path, count: int) -> np.ndarray:
    values = np.load(path, allow_pickle=False).astype(np.float32).reshape(-1)
    if values.size != count:
        raise ScaleRoutesError(
            f"Expected {count} values in {path}, found {values.size}"
        )
    return np.clip(values, 0.0, 1.0)


def robust_normalize(
    values: np.ndarray, floor: float, quantile: float
) -> tuple[np.ndarray, float]:
    """Normalize positive coverage deficits with the frozen robust quantile."""

    positive = values[values > floor]
    high = (
        float(np.quantile(positive, quantile))
        if positive.size
        else floor + 1.0e-6
    )
    high = max(high, floor + 1.0e-6)
    normalized = np.clip((values - floor) / (high - floor), 0.0, 1.0)
    return normalized.astype(np.float32), high


@torch.no_grad()
def build_scale_routes(arguments: argparse.Namespace) -> None:
    """Render coverage and materialize the frozen scale-route artifacts."""

    from mesh_renderer import NVDiffRenderer
    from optimization_full_gs_confidence_canonical_mvc import (
        apply_view_flame_pose,
        render_gaussian_alpha_map,
        restore_flame_pose,
        snapshot_flame_pose,
    )

    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gaussians, multiview_items, selected_timestep = load_views(arguments)
    device = gaussians._xyz.device
    gaussian_count = int(gaussians._xyz.shape[0])
    face_count = int(gaussians.faces.shape[0])
    binding = gaussians.binding.detach().long().clamp(0, face_count - 1)
    route_dir = Path(arguments.route_dir)
    target_geometry = _load_scalar(
        route_dir / "gaussian_tgt_geo.npy", gaussian_count
    )
    source_preservation = _load_scalar(
        route_dir / "gaussian_src_pres.npy", gaussian_count
    )
    hair_to_skin = _load_scalar(
        route_dir / "gaussian_hair2skin.npy", gaussian_count
    )

    face_score_sum = torch.zeros(face_count, device=device)
    face_seen_views = torch.zeros(face_count, device=device)
    face_hit_views = torch.zeros(face_count, device=device)
    pipeline = SimpleNamespace(
        debug=False,
        compute_cov3D_python=False,
        convert_SHs_python=False,
    )
    mesh_renderer = NVDiffRenderer()

    for view_index, (name, camera, _gt, pose, _confidence) in enumerate(
        multiview_items
    ):
        pose_snapshot = (
            snapshot_flame_pose(gaussians, selected_timestep)
            if pose is not None
            else None
        )
        if pose is not None:
            apply_view_flame_pose(gaussians, selected_timestep, pose)
        gaussian_alpha = (
            render_gaussian_alpha_map(gaussians, camera, pipeline)
            .detach()
            .float()
            .clamp(0, 1)
            .squeeze(0)
        )
        mesh = mesh_renderer.render_from_camera(
            gaussians.verts, gaussians.faces, camera
        )
        face_id = mesh["rast"][0, ..., -1].long() - 1
        mesh_alpha = (face_id >= 0).float()
        if gaussian_alpha.shape != mesh_alpha.shape:
            gaussian_alpha = functional.interpolate(
                gaussian_alpha[None, None],
                size=mesh_alpha.shape,
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).squeeze(0)

        raw_deficit = (mesh_alpha - gaussian_alpha).clamp(0, 1)
        deficit = (
            (raw_deficit - arguments.pixel_deficit_floor)
            / max(1.0 - arguments.pixel_deficit_floor, 1.0e-6)
        ).clamp(0, 1)
        valid = face_id >= 0
        ids = face_id[valid].clamp(0, face_count - 1)
        values = deficit[valid]
        sum_view = torch.zeros(face_count, device=device)
        count_view = torch.zeros(face_count, device=device)
        sum_view.scatter_add_(0, ids, values)
        count_view.scatter_add_(0, ids, torch.ones_like(values))
        seen = count_view > 0
        mean_view = sum_view / count_view.clamp_min(1.0)
        face_score_sum[seen] += mean_view[seen]
        face_seen_views[seen] += 1.0
        face_hit_views[seen] += (
            mean_view[seen] >= arguments.face_hit_threshold
        ).float()

        if pose_snapshot is not None:
            restore_flame_pose(
                gaussians, selected_timestep, pose_snapshot
            )

    face_mean = face_score_sum / face_seen_views.clamp_min(1.0)
    face_persistence = face_hit_views / face_seen_views.clamp_min(1.0)
    face_raw = face_mean * face_persistence.sqrt()
    face_raw_array = face_raw.cpu().numpy().astype(np.float32)
    face_normalized, _ = robust_normalize(
        face_raw_array,
        arguments.face_score_floor,
        arguments.normalize_quantile,
    )
    gaussian_deficit = face_normalized[binding.cpu().numpy()]
    scale_expand = (
        gaussian_deficit
        * target_geometry
        * (1.0 - source_preservation)
        * (1.0 - hair_to_skin)
    ).astype(np.float32)
    scale_shrink = (
        hair_to_skin * (1.0 - source_preservation)
    ).astype(np.float32)
    np.save(output_dir / "gaussian_scale_expand.npy", scale_expand)
    np.save(output_dir / "gaussian_scale_shrink.npy", scale_shrink)
