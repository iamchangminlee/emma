"""Typed command graph for the fixed native head-only map recipe."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from emma.paths import EMMS_SOURCE_ROOT
from emma.runtime.integrity import sha256_file

MOTION_FIELDS = "translation,rotation,neck_pose,jaw_pose,eyes_pose,expr"
ROUTE_QA_MAPS = (
    "tgt_geo,tgt_app,src_pres,surf_cover,hair,hair2skin,"
    "uncertain_region,composite"
)


@dataclass(frozen=True)
class NativeMapInputs:
    checkpoint: Path
    source_scene: Path
    camera: Path
    target_front: Path
    target_param: Path
    target_obj: Path
    target_template: Path
    neutral_motion: Path
    side_motion: Path
    parser_snapshot: Path


@dataclass(frozen=True)
class NativeMapLayout:
    material_dir: Path
    distribution_dir: Path
    source_hair_dir: Path
    mesh_render: Path
    route_raw: Path
    route_distribution: Path
    route: Path
    target_hair: Path
    route_render: Path


@dataclass(frozen=True)
class NativeMapCommandContext:
    style: str
    python: Path
    scientific_runtime: Path
    inputs: NativeMapInputs
    layout: NativeMapLayout


MapCommand = tuple[str, list[str]]


def initial_map_commands(context: NativeMapCommandContext) -> list[MapCommand]:
    """Return the four fixed commands that precede checkpoint counting."""

    python = str(context.python)
    runtime = context.scientific_runtime
    inputs = context.inputs
    layout = context.layout
    return [
        (
            "source-avatar-assets",
            [
                python,
                "-m",
                "emma.algorithms.editability.source.backend",
                "--reference-script",
                str(runtime / "ems4d/tools/build_source_avatar_assets.py"),
                "--",
                "--checkpoint",
                str(inputs.checkpoint),
                "--source-path",
                str(inputs.source_scene),
                "--material-dir",
                str(layout.material_dir),
                "--distribution-dir",
                str(layout.distribution_dir),
            ],
        ),
        (
            "source-hair",
            [
                python,
                "-m",
                "emma.algorithms.editability.source.hair",
                "--reference-script",
                str(runtime / "ems4d/analysis/build_source_hair_multiview.py"),
                "--",
                "--checkpoint",
                str(inputs.checkpoint),
                "--source-path",
                str(inputs.source_scene),
                "--material-dir",
                str(layout.material_dir),
                "--output-dir",
                str(layout.source_hair_dir),
                "--camera-ids",
                "0-15",
                "--ga-timestep",
                "0",
                "--parser-model",
                str(inputs.parser_snapshot),
                "--parser-device",
                "cuda",
                "--parser-max-side",
                "1024",
                "--selection-mode",
                "id",
                "--projected-mask-dilate",
                "0",
                "--parser-local-files-only",
            ],
        ),
        (
            "mesh-render",
            [
                python,
                "-m",
                "emma.algorithms.editability.target.mesh_render",
                "--reference-script",
                str(runtime / "ems4d/tools/render_mesh_views.py"),
                "--",
                "--source-path",
                str(inputs.source_scene),
                "--checkpoint",
                str(inputs.checkpoint),
                "--aligned-obj",
                str(inputs.target_template),
                "--vhap-param",
                str(inputs.target_param),
                "--texture-obj",
                str(inputs.target_obj),
                "--front-image",
                str(inputs.target_front),
                "--output-dir",
                str(layout.mesh_render),
                "--camera-ids",
                "0-15",
                "--front-id",
                "0",
                "--front-camera-json",
                str(inputs.camera),
                "--ga-timestep",
                "0",
                "--motion-npz",
                str(inputs.neutral_motion),
                "--motion-fields",
                MOTION_FIELDS,
                "--side-motion-npz",
                str(inputs.side_motion),
                "--side-motion-fields",
                MOTION_FIELDS,
                "--expected-view-count",
                "17",
                "--use-front-reference",
                "--spp",
                "1",
            ],
        ),
        (
            "base-routes",
            [
                python,
                "-m",
                "emma.algorithms.editability.routes.build",
                "--reference-script",
                str(runtime / "ems4d/tools/build_base_routes.py"),
                "--",
                "--character",
                context.style,
                "--target-obj",
                str(inputs.target_template),
                "--vhap-param",
                str(inputs.target_param),
                "--material-dir",
                str(layout.material_dir),
                "--source-path",
                str(inputs.source_scene),
                "--checkpoint",
                str(inputs.checkpoint),
                "--out-dir",
                str(layout.route_raw),
                "--human-mesh-space",
                "zero",
                "--tgt-app-min",
                "0.55",
                "--support-gamma",
                "0.75",
                "--support-gain",
                "1.15",
                "--disable-add-splat",
            ],
        ),
    ]


def remaining_map_commands(
    context: NativeMapCommandContext, *, gaussian_count: int
) -> list[MapCommand]:
    """Return the four fixed commands that consume the source point count."""

    python = str(context.python)
    runtime = context.scientific_runtime
    inputs = context.inputs
    layout = context.layout
    front_alpha = layout.mesh_render / "_mesh_alpha" / "00000_00.png"
    source_hair_map = layout.source_hair_dir / "gaussian_source_hair_final_mv.npy"
    source_hair_candidate = (
        layout.source_hair_dir / "gaussian_source_hair_candidate.npy"
    )
    source_hair_precision = (
        layout.source_hair_dir / "gaussian_source_hair_precision.npy"
    )
    return [
        (
            "target-distribution",
            [
                python,
                "-m",
                "emma.algorithms.editability.target.distribution",
                "--reference-script",
                str(runtime / "ems4d/analysis/build_target_distribution.py"),
                "--",
                "--character",
                context.style,
                "--human-checkpoint",
                str(inputs.checkpoint),
                "--route-dir",
                str(layout.route_raw),
                "--out-dir",
                str(layout.route_distribution),
                "--front-image",
                str(inputs.target_front),
                "--front-alpha",
                str(front_alpha),
                "--mesh-render-dir",
                str(layout.mesh_render),
                "--front-weight",
                "0.70",
                "--residual-luma-scale",
                "0.20",
                "--residual-chroma-scale",
                "0.045",
            ],
        ),
        (
            "target-hair-overlap",
            [
                python,
                "-m",
                "emma.algorithms.editability.target.hair",
                "--reference-script",
                str(runtime / "ems4d/analysis/build_front_hair_overlap.py"),
                "--",
                "--checkpoint",
                str(inputs.checkpoint),
                "--source_path",
                str(inputs.source_scene),
                "--front-image",
                str(inputs.target_front),
                "--camera-ids",
                "",
                "--out-dir",
                str(layout.target_hair),
                "--vhap-param",
                str(inputs.target_param),
                "--front-id",
                "0",
                "--front-camera-json",
                str(inputs.camera),
                "--motion-npz",
                str(inputs.neutral_motion),
                "--motion-fields",
                MOTION_FIELDS,
                "--ga-timestep",
                "0",
                "--mesh-alpha",
                str(front_alpha),
                "--face-hair-threshold",
                "0.08",
                "--hair-detect-mode",
                "parser",
                "--parser-model",
                str(inputs.parser_snapshot),
                "--parser-device",
                "cuda",
                "--parser-max-side",
                "1024",
                "--parser-local-files-only",
            ],
        ),
        (
            "refine-routes",
            [
                python,
                "-m",
                "emma.algorithms.editability.routes.refine",
                "--reference-script",
                str(runtime / "ems4d/analysis/refine_action_routes.py"),
                "--",
                "--character",
                context.style,
                "--in-route-dir",
                str(layout.route_distribution),
                "--out-dir",
                str(layout.route),
                "--material-dir",
                str(layout.material_dir),
                "--full-count",
                str(gaussian_count),
                "--support-start",
                str(gaussian_count),
                "--target-hair-luma-threshold",
                "0.28",
                "--target-hair-sat-threshold",
                "0.16",
                "--hair-core-source-floor",
                "0.95",
                "--hair-converted-volume",
                "0.45",
                "--hair-converted-target",
                "0.92",
                "--editable-coverage-floor",
                "0.35",
                "--high-deform-coverage-floor",
                "0.45",
                "--hair-uncertain-coverage",
                "0.60",
                "--front-image",
                str(inputs.target_front),
                "--target-hair-overlap-map",
                str(layout.target_hair / "gaussian_target_hair_mesh_overlap.npy"),
                "--target-visible-map",
                str(layout.target_hair / "gaussian_target_mesh_visible.npy"),
                "--source-hair-map",
                str(source_hair_map),
                "--source-hair-candidate-map",
                str(source_hair_candidate),
                "--source-hair-precision-map",
                str(source_hair_precision),
                "--hair-core-precision",
                "0.70",
                "--hair-boundary-precision",
                "0.30",
                "--hair-boundary-volume",
                "0.62",
                "--hair-spill-volume",
                "0.42",
                "--hair-keep-geom-max",
                "0.32",
                "--hair-keep-geom-strict",
                "0.12",
                "--hair-routing-mode",
                "normal",
                "--strict-source-lengths",
                "--disable-add-splat",
            ],
        ),
        (
            "route-render",
            [
                python,
                "-m",
                "emma.algorithms.editability.routes.render",
                "--reference-script",
                str(runtime / "ems4d/analysis/render_route_maps.py"),
                "--",
                "--checkpoint",
                str(inputs.checkpoint),
                "--source_path",
                str(inputs.source_scene),
                "--route_dir",
                str(layout.route),
                "--out_dir",
                str(layout.route_render),
                "--vhap_template_mesh",
                str(inputs.target_template),
                "--vhap-param",
                str(inputs.target_param),
                "--ga_mv_camera_ids",
                "0-15",
                "--ga_mv_timestep",
                "0",
                "--ga_mv_front_camera_ids",
                "",
                "--ga_mv_front_gt_path",
                str(inputs.target_front),
                "--ga_mv_extra_front_camera_json",
                str(inputs.camera),
                "--motion-npz",
                str(inputs.neutral_motion),
                "--motion-fields",
                MOTION_FIELDS,
                "--side-motion-npz",
                str(inputs.side_motion),
                "--side-motion-fields",
                MOTION_FIELDS,
                "--maps",
                ROUTE_QA_MAPS,
                "--white_background",
            ],
        ),
    ]


_IMPLEMENTATIONS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("source_avatar_primitives", "editability/source/materials.py", ("per_face_deviation", "per_face_residual", "classify_material")),
    ("source_checkpoint_decoder", "editability/source/assets.py", ("load_checkpoint_arrays",)),
    ("source_flame_semantics", "editability/source/materials.py", ("canonical_fine_face_labels",)),
    ("source_distribution_prior", "editability/source/assets.py", ("build_distribution_prior",)),
    ("source_material_labels", "editability/source/materials.py", ("build_material_labels",)),
    ("source_material_diagnostics", "editability/source/materials.py", ("save_label_sheet", "save_legend")),
    ("source_material_remap", "editability/source/materials.py", ("remap_material_labels_from_prune",)),
    ("source_asset_orchestration", "editability/source/assets.py", ("main",)),
    ("source_hair_masks", "editability/source/hair_render.py", ("source_label_rgb_hair", "source_hair_candidate")),
    ("source_hair_argument_schemas", "editability/adapters/renderer.py", ("install_argument_schemas",)),
    ("source_hair_stage", "editability/source/hair.py", ("main",)),
    ("target_hair_stage", "editability/target/hair.py", ("main",)),
    ("target_distribution_stage", "editability/target/distribution.py", ("main",)),
    ("route_refinement_stage", "editability/routes/refine.py", ("main",)),
    ("base_route_stage", "editability/routes/build.py", ("main",)),
    ("route_render_stage", "editability/routes/render.py", ("main",)),
    ("mesh_render_stage", "editability/target/mesh_render.py", ("main",)),
    ("mesh_depth_raster", "editability/target/mesh_depth.py", ("rasterize_mesh_depth_cpu",)),
    ("mesh_dependencies", "editability/adapters/multiview_dependencies.py", ("install_mesh_dependencies",)),
    ("canonical_multiview_assembly", "editability/adapters/multiview.py", ("build_ga_scene_multiview_items",)),
    ("canonical_multiview_dependencies", "editability/adapters/multiview_dependencies.py", ("install_multiview_dependencies",)),
    ("target_hair_model_loader", "editability/adapters/renderer.py", ("install_model_loader",)),
    ("route_render_model_loader", "editability/adapters/renderer.py", ("install_model_loader",)),
    ("source_hair_target_helpers", "editability/adapters/multiview_dependencies.py", ("install_target_helpers",)),
    ("source_hair_checkpoint_loader", "editability/adapters/renderer.py", ("install_checkpoint_loader",)),
    ("source_hair_render_primitives", "editability/source/hair_render.py", ("project_gaussian_centers_to_pixels", "render_current_bound_mesh_alpha")),
    ("source_hair_gaussian_renderer", "editability/adapters/renderer.py", ("install_gaussian_render",)),
)


def native_map_override_records() -> dict[str, dict[str, Any]]:
    """Hash the exact active implementation files in stable stage order."""

    root = EMMS_SOURCE_ROOT / "src" / "emma" / "algorithms"
    records: dict[str, dict[str, Any]] = {}
    for identifier, filename, symbols in _IMPLEMENTATIONS:
        path = root / filename
        records[identifier] = {
            "status": "active-source-bound",
            "production_binding_symbols": list(symbols),
            "implementation": {
                "path": str(path),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            },
        }
    return records
