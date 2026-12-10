"""Exact scientific commands used by the Python-native Full V11 optimizer."""

from __future__ import annotations

from pathlib import Path

from emma.optimization.context import OptimizationContext
from emma.optimization.process import PYTHON


def preblend(context: OptimizationContext) -> list[str | Path]:
    recipe = context.recipe
    controls = context.paths.controls_dir
    return [
        PYTHON,
        "-m",
        "emma.algorithms.preblend",
        "--source-checkpoint",
        context.inputs.checkpoint,
        "--target-local",
        controls / "gaussian_splat_transport_target_local.npy",
        "--transport-mask",
        controls / "gaussian_splat_transport_mask.npy",
        "--src-pres-mask",
        context.inputs.route_dir / "gaussian_src_pres.npy",
        "--output-dir",
        context.paths.preblend_dir,
        "--blends",
        str(recipe.preblend),
        "--transport-floor",
        str(recipe.preblend_transport_floor),
        "--src-pres-max",
        str(recipe.preblend_src_pres_max),
        "--save-device",
        "cuda",
    ]


def scale_routes(context: OptimizationContext) -> list[str | Path]:
    camera = context.recipe.camera
    target_param: str | Path = (
        context.inputs.target_param
        if getattr(context.recipe, "target_mesh_refinement_enabled", True)
        else ""
    )
    return [
        PYTHON,
        "-m",
        "emma.algorithms.scale_routes",
        "--source-path",
        context.inputs.source_scene,
        "--checkpoint",
        context.paths.preblend_checkpoint,
        "--vhap-param",
        target_param,
        "--front-image",
        context.inputs.target_front,
        "--route-dir",
        context.inputs.route_dir,
        "--output-dir",
        context.paths.scale_dir,
        "--camera-ids",
        camera.camera_ids,
        "--front-id",
        str(camera.front_view_id),
        "--front-camera-json",
        context.inputs.front_camera,
        "--front-motion-npz",
        context.inputs.neutral_motion,
        "--front-motion-fields",
        camera.motion_fields,
        "--side-motion-npz",
        context.inputs.side_motion,
        "--side-motion-fields",
        camera.motion_fields,
    ]


def derive_identity_lineage(context: OptimizationContext) -> list[str | Path]:
    lineage = context.paths.topology_dir / "source_identity_indices.npy"
    manifest = context.paths.topology_dir / "source_identity_manifest.json"
    return [
        PYTHON,
        "-m",
        "emma.algorithms.topology_lineage",
        "--source-checkpoint",
        context.paths.preblend_checkpoint,
        "--checkpoint",
        context.paths.coverage_checkpoint,
        "--lineage",
        lineage,
        "--manifest",
        manifest,
        "--require-identity",
    ]


def materialize_warmup_routes(context: OptimizationContext) -> list[str | Path]:
    lineage = context.paths.topology_dir / "source_identity_indices.npy"
    return [
        PYTHON,
        "-m",
        "emma.algorithms.route_materializer",
        "materialize",
        "--stage",
        "source_identity",
        "--checkpoint",
        context.paths.coverage_checkpoint,
        "--lineage",
        lineage,
        "--root-lineage",
        lineage,
        "--output-dir",
        context.paths.warmup_routes,
        "--route-dir",
        context.inputs.route_dir,
        "--control-dir",
        context.paths.controls_dir,
        "--scale-dir",
        context.paths.scale_dir,
        "--base-env",
        context.paths.compatibility_map_env,
    ]


def validate_routes(context: OptimizationContext, checkpoint: Path, route_dir: Path) -> list[str | Path]:
    return [
        PYTHON,
        "-m",
        "emma.algorithms.route_materializer",
        "validate",
        "--checkpoint",
        checkpoint,
        "--route-dir",
        route_dir,
        "--skip-hash-report",
    ]


__all__ = [
    "derive_identity_lineage",
    "materialize_warmup_routes",
    "preblend",
    "scale_routes",
    "validate_routes",
]
