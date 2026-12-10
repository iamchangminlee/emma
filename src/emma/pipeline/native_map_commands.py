"""Typed command graph for the fixed native head-only map recipe."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


MOTION_FIELDS = "translation,rotation,neck_pose,jaw_pose,eyes_pose,expr"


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


@dataclass(frozen=True)
class NativeMapCommandContext:
    style: str
    python: Path
    inputs: NativeMapInputs
    layout: NativeMapLayout


MapCommand = tuple[str, list[str]]


def initial_map_commands(context: NativeMapCommandContext) -> list[MapCommand]:
    """Return the four fixed commands that precede checkpoint counting."""

    python = str(context.python)
    inputs = context.inputs
    layout = context.layout
    return [
        (
            "source-avatar-assets",
            [
                python,
                "-m",
                "emma.algorithms.editability.source.assets",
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
    ]
