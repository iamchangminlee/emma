"""Typed Full V11 contract for the RouteCore optimizer launcher.

The historical launcher accepted hundreds of experiment flags.  EMMS only
needs the four configurations used by the approved Full V11 graph.  Keeping
those configurations explicit makes accidental fallback to an ambient default
impossible while the underlying GA optimization loop is migrated separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping


class RouteCoreContractError(RuntimeError):
    """Raised when a Full V11 RouteCore launch is incomplete or ambiguous."""


ROUTE_FILENAMES = {
    "src_pres": "gaussian_src_pres.npy",
    "tgt_geo": "gaussian_tgt_geo.npy",
    "tgt_app": "gaussian_tgt_app.npy",
    "surf_cover": "gaussian_surf_cover.npy",
    "hair": "gaussian_hair.npy",
    "hair2skin": "gaussian_hair2skin.npy",
    "geo_edit": "gaussian_geo_edit.npy",
    "app_edit": "gaussian_app_edit.npy",
    "opacity_edit": "gaussian_opacity_edit.npy",
    "source_alpha_preserve": "gaussian_source_alpha_preserve.npy",
    "transport_mask": "gaussian_splat_transport_mask.npy",
    "transport_target": "gaussian_splat_transport_target_local.npy",
    "scale_expand": "gaussian_scale_expand.npy",
    "scale_shrink": "gaussian_scale_shrink.npy",
}


@dataclass(frozen=True)
class RouteCoreInputs:
    """Every path and camera value consumed by one GA optimizer process."""

    identity: str
    source_scene: Path
    source_checkpoint: Path
    initial_checkpoint: Path
    model_path: Path
    template_obj: Path
    target_param: Path
    target_texture_obj: Path
    front_gt: Path
    flame_motion_dir: Path
    front_camera_json: Path
    front_motion_npz: Path
    side_motion_npz: Path
    distribution_prior_dir: Path
    camera_ids: str
    front_camera_ids: str
    canonical_front_indices: str
    view_count: int
    motion_fields: str
    routes: Mapping[str, Path]


@dataclass(frozen=True)
class RouteCoreOptions:
    """Result-affecting options for one approved Full V11 RouteCore stage."""

    iterations: int
    log_interval: int = 100
    route_geo_floor: float = 0.15
    route_app_floor: float = 0.10
    route_opacity_floor: float = 0.25
    source_alpha_floor_weight: float = 0.08
    mesh_sil_weight: float = 1.0
    mesh_outside_weight: float = 1.0
    mesh_rgb_weight: float = 0.8
    mesh_rgb_ssim_weight: float = 0.0
    mesh_rgb_gradient_weight: float = 0.2
    mesh_rgb_spurious_gradient_weight: float = 0.0
    mesh_rgb_spurious_gradient_margin: float = 0.01
    mesh_rgb_lowpass: int = 1
    mesh_rgb_mask: str | Path = "route"
    mesh_rgb_mask_pad_value: float = 0.0
    mesh_rgb_features_only: bool = True
    runtime_mesh_outside_opacity_weight: float = 0.0
    runtime_mesh_outside_ratio_floor: float = 0.90
    runtime_mesh_outside_mass_floor: float = 0.05
    runtime_mesh_outside_opacity_cap: float = 0.05
    runtime_mesh_outside_hard_cap_interval: int = 0
    runtime_mesh_outside_hard_cap_src_pres_max: float = 0.25
    runtime_mesh_outside_hard_cap_geo_max: float = 1.0
    runtime_mesh_outside_geometry_interval: int = 25
    runtime_mesh_outside_geometry_ratio_floor: float = 0.90
    runtime_mesh_outside_geometry_xyz_ratio_floor: float = 0.90
    runtime_mesh_outside_geometry_xyz_blend: float = 0.0
    runtime_mesh_outside_geometry_scale_decay: float = 1.0
    runtime_mesh_outside_geometry_src_pres_max: float = 1.0
    runtime_mesh_outside_geometry_fallback_scale_max: float = 0.0
    runtime_mesh_outside_geometry_fallback_ratio_floor: float = 0.90
    runtime_mesh_outside_geometry_fallback_force_ratio_floor: float = 0.90
    runtime_mesh_outside_geometry_fallback_src_pres_max: float = 0.25
    runtime_mesh_outside_geometry_fallback_start_iter: int = 150
    runtime_mesh_outside_geometry_fallback_opacity_cap: float = 0.001
    runtime_mesh_disconnected_alpha_threshold: float = 0.02
    runtime_mesh_disconnected_src_pres_max: float = 0.25
    runtime_mesh_disconnected_only: bool = True
    distribution_mode: str = "full_local"
    kinematic_mode: str = "route_trust"
    xyz_residual_weight: float = 0.05
    xyz_residual_margin: float = 0.020
    opacity_mode: str = "frozen"
    scale_mode: str = "current"
    feature_lr: float = -1.0
    opacity_lr: float = -1.0
    scaling_lr: float = -1.0
    rotation_lr: float = -1.0
    freeze_spatial: bool = False
    freeze_xyz: bool = False
    cache_pose_states: bool = True
    cache_targets_gpu: bool = True
    skip_unused_render_outputs: bool = True
    preserve_pose_cache_restore: bool = True
    defer_monitor_stats: bool = True
    skip_zero_weight_preparation: bool = True
    skip_diagnostics: bool = True

    def validate(self) -> None:
        if self.iterations <= 0:
            raise RouteCoreContractError("iterations must be positive")
        if self.log_interval <= 0:
            raise RouteCoreContractError("log_interval must be positive")
        if self.distribution_mode not in {"none", "structural", "full", "full_local"}:
            raise RouteCoreContractError(
                f"unsupported distribution mode: {self.distribution_mode}"
            )
        if self.kinematic_mode not in {"none", "route_trust"}:
            raise RouteCoreContractError(
                f"unsupported kinematic mode: {self.kinematic_mode}"
            )
        if self.opacity_mode not in {"current", "frozen"}:
            raise RouteCoreContractError(f"unsupported opacity mode: {self.opacity_mode}")
        if self.scale_mode not in {"current", "frozen"}:
            raise RouteCoreContractError(f"unsupported scale mode: {self.scale_mode}")


def resolve_route_paths(base_dir: Path, override_dir: Path) -> dict[str, Path]:
    """Resolve the complete 14-route set without padding or fallback roots."""

    result: dict[str, Path] = {}
    missing: list[str] = []
    for name, filename in ROUTE_FILENAMES.items():
        override = override_dir / filename
        base = base_dir / filename
        path = override if override.is_file() else base
        if not path.is_file() or path.is_symlink():
            missing.append(f"{name}: {override} or {base}")
        else:
            result[name] = path
    if missing:
        raise RouteCoreContractError(
            "missing complete RouteCore route set:\n" + "\n".join(missing)
        )
    return result


def validate_inputs(inputs: RouteCoreInputs, options: RouteCoreOptions) -> None:
    """Fail closed before constructing a scientific optimizer command."""

    options.validate()
    required = {
        "source scene": inputs.source_scene,
        "source checkpoint": inputs.source_checkpoint,
        "initial checkpoint": inputs.initial_checkpoint,
        "template mesh": inputs.template_obj,
        "target parameter": inputs.target_param,
        "target texture mesh": inputs.target_texture_obj,
        "front target": inputs.front_gt,
        "FLAME motion directory": inputs.flame_motion_dir,
        "front camera": inputs.front_camera_json,
        "front motion": inputs.front_motion_npz,
        "side motion": inputs.side_motion_npz,
    }
    for label, path in required.items():
        if not path.exists() or path.is_symlink():
            raise RouteCoreContractError(f"missing or unsafe {label}: {path}")
    if set(inputs.routes) != set(ROUTE_FILENAMES):
        raise RouteCoreContractError("RouteCore inputs do not contain exactly 14 routes")
    for name, path in inputs.routes.items():
        if not path.is_file() or path.is_symlink():
            raise RouteCoreContractError(f"missing or unsafe route {name}: {path}")
    if options.distribution_mode != "none" or options.kinematic_mode != "none":
        if not inputs.distribution_prior_dir.is_dir() or inputs.distribution_prior_dir.is_symlink():
            raise RouteCoreContractError(
                f"missing distribution prior: {inputs.distribution_prior_dir}"
            )


def build_optimizer_parser(detached: ModuleType) -> tuple[Any, Any, Any, Any]:
    """Return the parser and parameter groups without changing their order."""

    parser = detached.ArgumentParser(
        description="Joint optimization: multi-view confidence + animation"
    )
    model = detached.ModelParams(parser)
    optimization = detached.OptimizationParams(parser)
    pipeline = detached.PipelineParams(parser)
    detached.add_optimizer_args(parser)
    parser.add_argument(
        "--fast-skip-unused-render-outputs",
        action="store_true",
        default=detached.SUPPRESS,
        help="Skip renderer outputs that this optimizer never consumes.",
    )
    parser.add_argument(
        "--fast-defer-monitor-stats",
        action="store_true",
        default=detached.SUPPRESS,
        help="Batch metric-only canonical MVC scalar transfers at iteration end.",
    )
    parser.add_argument(
        "--fast-skip-zero-weight-prep",
        action="store_true",
        default=detached.SUPPRESS,
        help="Skip side-photo/depth preparation when weights are exactly zero.",
    )
    parser.add_argument(
        "--fast-skip-routecore-diagnostics",
        action="store_true",
        default=detached.SUPPRESS,
        help="Skip routecore visualization renders and diagnostic PNGs.",
    )
    parser.add_argument(
        "--fast-preserve-pose-cache-restore",
        action="store_true",
        default=detached.SUPPRESS,
        help="Restore the iteration-start FLAME mesh state after every MV view.",
    )
    return parser, model, optimization, pipeline
