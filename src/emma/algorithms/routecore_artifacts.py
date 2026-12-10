"""Authenticate RouteCore inputs and publish a compact launch recipe."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from emma.algorithms.routecore_artifact_support import (
    RouteCoreArtifactError,
    _array_record,
    _cached_sha256,
    _checkpoint_count,
    _file_record,
    _json_value,
    _write_exclusive,
)
from emma.algorithms.routecore_stages import RouteCoreStage
from emma.optimization.process import GA_ROOT
from emma.runtime.profile import fingerprint


PRIOR_FILENAMES = (
    "source_rgb.npy",
    "source_opacity.npy",
    "source_log_scale.npy",
    "source_log_scale_axes.npy",
    "source_xyz_face_residual.npy",
    "source_color_dev.npy",
    "source_opacity_dev.npy",
    "source_scale_dev.npy",
    "source_bright_low_op_risk.npy",
    "source_gray_low_op_risk.npy",
    "source_distribution_weight.npy",
    "source_distribution_color_weight.npy",
    "source_distribution_opacity_weight.npy",
    "source_distribution_scale_weight.npy",
    "source_distribution_risk_weight.npy",
)

_SHARED_ALGORITHMS = {
    "human_distribution.py",
    "map_source_hair_render_primitives.py",
    "photometric_losses.py",
    "route_gradients.py",
    "runtime_mesh_outside.py",
    "runtime_mesh_responsibility.py",
    "source_anchor.py",
}
_EVALUATION_MODULES = (
    "camera_geometry.py",
    "flame_identity.py",
    "flame_motion.py",
)


@dataclass(frozen=True)
class _RouteCoreRecipeInventory:
    initial_count: int
    source_count: int
    routes: dict[str, dict[str, Any]]
    prior: dict[str, dict[str, Any]]
    scientific_inputs: dict[str, dict[str, Any]]
    command: list[str]


def _collect_recipe_inventory(stage: RouteCoreStage) -> _RouteCoreRecipeInventory:
    inputs = stage.inputs
    initial_count = _checkpoint_count(inputs.initial_checkpoint)
    source_count = _checkpoint_count(inputs.source_checkpoint)
    routes = {
        name: _array_record(path, expected_count=initial_count)
        for name, path in sorted(inputs.routes.items())
    }
    prior = {
        filename: _array_record(
            inputs.distribution_prior_dir / filename,
            expected_count=source_count,
        )
        for filename in PRIOR_FILENAMES
    }
    scientific_inputs = {
        "template_obj": _file_record(inputs.template_obj),
        "target_param": _file_record(inputs.target_param),
        "target_texture_obj": _file_record(inputs.target_texture_obj),
        "front_gt": _file_record(inputs.front_gt),
        "front_camera_json": _file_record(inputs.front_camera_json),
        "front_motion_npz": _file_record(inputs.front_motion_npz),
        "side_motion_npz": _file_record(inputs.side_motion_npz),
    }
    return _RouteCoreRecipeInventory(
        initial_count=initial_count,
        source_count=source_count,
        routes=routes,
        prior=prior,
        scientific_inputs=scientific_inputs,
        command=list(map(str, stage.command)),
    )


def active_routecore_sources() -> tuple[Path, ...]:
    """Return the readable source closure installed into RouteCore."""

    algorithms = Path(__file__).resolve().parent
    evaluation = algorithms.parent / "evaluation"
    sources = {
        path.resolve()
        for pattern in ("routecore_*.py", "canonical_mvc_*.py")
        for path in algorithms.glob(pattern)
        if "artifact_override" not in path.name
        and path.name not in {"routecore_artifact_protocols.py"}
    }
    sources.update((algorithms / name).resolve() for name in _SHARED_ALGORITHMS)
    sources.update((evaluation / name).resolve() for name in _EVALUATION_MODULES)
    return tuple(sorted(sources, key=lambda path: path.as_posix()))


def _source_records() -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in active_routecore_sources():
        key = f"{path.parent.name}/{path.name}"
        records[key] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": _cached_sha256(path),
        }
    return records


def _build_recipe_document(
    stage: RouteCoreStage,
    inventory: _RouteCoreRecipeInventory,
) -> dict[str, Any]:
    inputs = stage.inputs
    return {
        "schema_version": 63,
        "kind": "emms.native-routecore-recipe",
        "stage": stage.stage_name,
        "identity": inputs.identity,
        "iterations": stage.options.iterations,
        "initial_checkpoint": {
            "path": str(inputs.initial_checkpoint.resolve()),
            "gaussians": inventory.initial_count,
        },
        "source_checkpoint": {
            "path": str(inputs.source_checkpoint.resolve()),
            "gaussians": inventory.source_count,
        },
        "routes": inventory.routes,
        "human_distribution_prior": {
            "path": str(inputs.distribution_prior_dir.resolve()),
            "cardinality": inventory.source_count,
            "files": inventory.prior,
        },
        "scientific_inputs": inventory.scientific_inputs,
        "camera": {
            "camera_ids": inputs.camera_ids,
            "front_camera_ids": inputs.front_camera_ids,
            "canonical_front_indices": inputs.canonical_front_indices,
            "view_count": inputs.view_count,
            "motion_fields": inputs.motion_fields,
        },
        "options": _json_value(asdict(stage.options)),
        "optimizer": {
            "path": str((GA_ROOT / "optimize_character.py").resolve()),
            "sha256": _cached_sha256(GA_ROOT / "optimize_character.py"),
            "argv": inventory.command,
            "argv_sha256": fingerprint(inventory.command),
        },
        "scientific_sources": _source_records(),
        "rendered_animation_supervision": {
            "active": False,
            "reason": "optimizer argv contains --skip_animation",
        },
        "legacy_launcher_used": False,
        "legacy_paths_opened": 0,
        "network_fallback": False,
    }


def publish_routecore_recipe(stage: RouteCoreStage) -> dict[str, Any]:
    """Fail closed on consumed inputs, then seal the launch before execution."""

    inventory = _collect_recipe_inventory(stage)
    if "--skip_animation" not in inventory.command:
        raise RouteCoreArtifactError("RouteCore command enabled animation supervision")
    document = _build_recipe_document(stage, inventory)
    stage.inputs.model_path.mkdir(parents=True, exist_ok=False)
    destination = stage.inputs.model_path / "routecore_recipe.json"
    _write_exclusive(destination, document)
    return {
        "operation": "native-routecore-recipe-v63",
        "stage": stage.stage_name,
        "path": str(destination),
        "manifest_payload_sha256": fingerprint(document),
        "route_count": len(inventory.routes),
        "checkpoint_gaussians": inventory.initial_count,
        "scientific_source_count": len(document["scientific_sources"]),
    }


__all__ = [
    "PRIOR_FILENAMES",
    "RouteCoreArtifactError",
    "active_routecore_sources",
    "publish_routecore_recipe",
]
