"""Build scale-specific Gaussian routes from multi-view coverage deficits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image

class ScaleRoutesError(RuntimeError):
    """Raised when scale-route inputs or rendered coverage are invalid."""


def _load_scalar(path: Path, count: int) -> np.ndarray:
    values = np.load(path, allow_pickle=False).astype(np.float32).reshape(-1)
    if values.size != count:
        raise ScaleRoutesError(
            f"Expected {count} values in {path}, found {values.size}"
        )
    return np.clip(values, 0.0, 1.0)


def _gray_image(value: torch.Tensor) -> Image.Image:
    array = value.detach().float().squeeze().clamp(0, 1).cpu().numpy()
    return Image.fromarray(
        (array * 255.0 + 0.5).astype(np.uint8), mode="L"
    )


def _rgb_image(value: torch.Tensor) -> Image.Image:
    array = (
        value.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    )
    return Image.fromarray(
        (array * 255.0 + 0.5).astype(np.uint8), mode="RGB"
    )


def _deficit_overlay(
    rgb: torch.Tensor, deficit: torch.Tensor
) -> Image.Image:
    weight = deficit.detach().float().clamp(0, 1)
    if weight.ndim == 2:
        weight = weight.unsqueeze(0)
    red = torch.zeros_like(rgb)
    red[0] = 1.0
    output = (
        rgb.detach().float().clamp(0, 1) * (1.0 - 0.75 * weight)
        + red * (0.75 * weight)
    )
    return _rgb_image(output)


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


def _statistics(values: np.ndarray) -> dict[str, float]:
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    quantiles = np.quantile(flat, [0.5, 0.9, 0.99])
    return {
        "mean": float(flat.mean()),
        "median": float(quantiles[0]),
        "p90": float(quantiles[1]),
        "p99": float(quantiles[2]),
        "max": float(flat.max()),
    }


def _load_gaussian_model(arguments: argparse.Namespace) -> tuple[Any, Any]:
    from optimization_full_gs_confidence_canonical_mvc import (
        load_checkpoint,
        replace_flame_shape_static_from_npz,
    )
    from render_texture_flame import build_dummy_args_for_extract
    from scene import Scene
    from scene.flame_gaussian_model import FlameGaussianModel

    dataset, optimization = build_dummy_args_for_extract(
        arguments.source_path,
        str(Path(arguments.output_dir) / "_dummy_scene"),
    )
    dataset.bind_to_mesh = True
    Path(dataset.model_path).mkdir(parents=True, exist_ok=True)
    gaussians = FlameGaussianModel(
        dataset.sh_degree,
        dataset.disable_flame_static_offset,
        dataset.not_finetune_flame_params,
        n_shape=300,
    )
    scene = Scene(dataset, gaussians, load_iteration=None, shuffle=False)
    load_checkpoint(
        gaussians,
        optimization,
        arguments.checkpoint,
        different_data=True,
    )
    if arguments.vhap_param:
        replace_flame_shape_static_from_npz(gaussians, arguments.vhap_param)
    gaussians.select_mesh_by_timestep(0)
    return gaussians, scene


@torch.no_grad()
def build_scale_routes(arguments: argparse.Namespace) -> dict[str, Any]:
    """Render coverage and materialize the frozen scale-route artifacts."""

    from gaussian_renderer import render
    from mesh_renderer import NVDiffRenderer
    from optimization_full_gs_confidence_canonical_mvc import (
        apply_view_flame_pose,
        build_ga_scene_multiview_items,
        render_gaussian_alpha_map,
        restore_flame_pose,
        snapshot_flame_pose,
    )

    output_dir = Path(arguments.output_dir)
    view_dir = output_dir / "views"
    output_dir.mkdir(parents=True, exist_ok=True)
    view_dir.mkdir(parents=True, exist_ok=True)

    load_arguments = SimpleNamespace(
        checkpoint=arguments.checkpoint,
        source_path=arguments.source_path,
        out_dir=str(output_dir),
        vhap_param=arguments.vhap_param,
        vhap_template_mesh="",
        flame_motion_source_dir="",
        flame_motion_fields="",
        ga_mv_camera_ids=arguments.camera_ids,
        ga_mv_timestep=arguments.ga_timestep,
        ga_mv_front_camera_ids=(
            "" if arguments.front_camera_json else str(arguments.front_id)
        ),
        ga_mv_front_gt_path=arguments.front_image,
        ga_mv_extra_front_camera_json=arguments.front_camera_json,
        ga_mv_front_motion_npz=arguments.front_motion_npz,
        ga_mv_front_motion_fields=arguments.front_motion_fields,
        ga_mv_side_motion_npz=arguments.side_motion_npz,
        ga_mv_side_motion_fields=arguments.side_motion_fields,
        white_background=True,
    )
    model_arguments = argparse.Namespace(
        source_path=arguments.source_path,
        output_dir=str(output_dir),
        checkpoint=arguments.checkpoint,
        vhap_param=arguments.vhap_param,
    )
    gaussians, scene = _load_gaussian_model(model_arguments)
    gaussians.select_mesh_by_timestep(int(arguments.ga_timestep))
    multiview_items, selected_timestep = build_ga_scene_multiview_items(
        scene, load_arguments
    )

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
    background = torch.ones(3, device=device)
    mesh_renderer = NVDiffRenderer()
    view_records: list[dict[str, Any]] = []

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
        package = render(camera, gaussians, pipeline, background)
        rgb = package["render"].detach().clamp(0, 1)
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

        if str(name).startswith("extra_front_"):
            camera_id = arguments.front_id
        else:
            try:
                camera_id = int(
                    str(name).split("ga_cam_", 1)[1].split("_", 1)[0]
                )
            except Exception:
                camera_id = view_index
        _rgb_image(rgb).save(view_dir / f"cam_{camera_id:02d}_rgb.png")
        _gray_image(mesh_alpha).save(
            view_dir / f"cam_{camera_id:02d}_mesh_alpha.png"
        )
        _gray_image(gaussian_alpha).save(
            view_dir / f"cam_{camera_id:02d}_gs_alpha.png"
        )
        _gray_image(deficit).save(
            view_dir / f"cam_{camera_id:02d}_deficit.png"
        )
        _deficit_overlay(rgb, deficit).save(
            view_dir / f"cam_{camera_id:02d}_deficit_overlay.png"
        )
        view_records.append(
            {
                "camera_id": camera_id,
                "mean_deficit": (
                    float(deficit[valid].mean().item()) if valid.any() else 0.0
                ),
                "hit_pixels": int((deficit > 0).sum().item()),
            }
        )
        if pose_snapshot is not None:
            restore_flame_pose(
                gaussians, selected_timestep, pose_snapshot
            )

    face_mean = face_score_sum / face_seen_views.clamp_min(1.0)
    face_persistence = face_hit_views / face_seen_views.clamp_min(1.0)
    face_raw = face_mean * face_persistence.sqrt()
    face_raw_array = face_raw.cpu().numpy().astype(np.float32)
    face_mean_array = face_mean.cpu().numpy().astype(np.float32)
    face_persistence_array = (
        face_persistence.cpu().numpy().astype(np.float32)
    )
    face_normalized, normalization_high = robust_normalize(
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
    scale_gate = np.maximum(scale_expand, scale_shrink).astype(np.float32)

    arrays = {
        "face_coverage_deficit_mean": face_mean_array,
        "face_coverage_deficit_persistence": face_persistence_array,
        "face_coverage_deficit_raw": face_raw_array,
        "face_coverage_deficit": face_normalized,
        "gaussian_coverage_deficit": gaussian_deficit.astype(np.float32),
        "gaussian_scale_expand": scale_expand,
        "gaussian_scale_shrink": scale_shrink,
        "gaussian_scale_gate": scale_gate,
    }
    for name, values in arrays.items():
        np.save(output_dir / f"{name}.npy", values)

    summary = {
        "checkpoint": arguments.checkpoint,
        "route_dir": str(route_dir),
        "vhap_param": arguments.vhap_param,
        "selected_timestep": int(selected_timestep),
        "num_views": len(multiview_items),
        "num_faces": face_count,
        "num_gaussians": gaussian_count,
        "thresholds": {
            "pixel_deficit_floor": arguments.pixel_deficit_floor,
            "face_hit_threshold": arguments.face_hit_threshold,
            "face_score_floor": arguments.face_score_floor,
            "normalize_quantile": arguments.normalize_quantile,
            "normalization_high": normalization_high,
        },
        "stats": {
            "face_deficit": _statistics(face_normalized),
            "gaussian_deficit": _statistics(gaussian_deficit),
            "scale_expand": _statistics(scale_expand),
            "scale_shrink": _statistics(scale_shrink),
            "scale_gate": _statistics(scale_gate),
        },
        "views": view_records,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vhap-param", required=True)
    parser.add_argument("--front-image", required=True)
    parser.add_argument("--route-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--camera-ids", default="0-15")
    parser.add_argument("--front-id", type=int, default=8)
    parser.add_argument("--front-camera-json", default="")
    parser.add_argument("--front-motion-npz", default="")
    parser.add_argument(
        "--front-motion-fields",
        default="translation,rotation,neck_pose,jaw_pose,eyes_pose,expr",
    )
    parser.add_argument("--side-motion-npz", default="")
    parser.add_argument(
        "--side-motion-fields",
        default="translation,rotation,neck_pose,jaw_pose,eyes_pose,expr",
    )
    parser.add_argument("--ga-timestep", type=int, default=0)
    parser.add_argument("--pixel-deficit-floor", type=float, default=0.08)
    parser.add_argument("--face-hit-threshold", type=float, default=0.05)
    parser.add_argument("--face-score-floor", type=float, default=0.025)
    parser.add_argument("--normalize-quantile", type=float, default=0.99)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    summary = build_scale_routes(arguments)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ScaleRoutesError",
    "build_scale_routes",
    "build_parser",
    "main",
    "robust_normalize",
]
