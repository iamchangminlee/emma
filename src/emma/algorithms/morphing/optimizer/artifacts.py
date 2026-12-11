"""Authenticate Optimizer inputs and publish a compact launch recipe."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from emma.algorithms.morphing.optimizer.schedule import OptimizerStage, optimizer_settings
from emma.optimization.process import GA_ROOT, sha256
from emma.algorithms.editability.routes.materialize import checkpoint_count
from emma.optimization.settings import SOURCE_PRIORS
from emma.runtime.integrity import fingerprint, write_exclusive


@dataclass(frozen=True)
class _OptimizerRecipeInventory:
    initial_count: int
    source_count: int
    routes: dict[str, dict[str, Any]]
    prior: dict[str, dict[str, Any]]
    scientific_inputs: dict[str, dict[str, Any]]


def _collect_recipe_inventory(stage: OptimizerStage) -> _OptimizerRecipeInventory:
    inputs = stage.inputs
    initial_count = checkpoint_count(inputs.initial_checkpoint)
    source_count = checkpoint_count(inputs.source_checkpoint)
    routes = {
        name: _array_record(path, expected_count=initial_count)
        for name, path in sorted(inputs.routes.items())
    }
    prior = {
        filename: _array_record(
            inputs.distribution_prior_dir / filename,
            expected_count=source_count,
        )
        for filename in SOURCE_PRIORS.values()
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
    return _OptimizerRecipeInventory(
        initial_count=initial_count,
        source_count=source_count,
        routes=routes,
        prior=prior,
        scientific_inputs=scientific_inputs,
    )


def _build_recipe_document(
    stage: OptimizerStage,
    inventory: _OptimizerRecipeInventory,
) -> dict[str, Any]:
    inputs = stage.inputs
    return {
        "schema_version": 64,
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
            "settings": optimizer_settings(inputs, stage.options),
        },
    }


def publish_routecore_recipe(stage: OptimizerStage) -> dict[str, Any]:
    """Fail closed on consumed inputs, then seal the launch before execution."""

    inventory = _collect_recipe_inventory(stage)
    document = _build_recipe_document(stage, inventory)
    stage.inputs.model_path.mkdir(parents=True, exist_ok=False)
    destination = stage.inputs.model_path / "routecore_recipe.json"
    document["manifest_payload_sha256"] = fingerprint(document)
    write_exclusive(destination, json.dumps(document, indent=2).encode())
    return {
        "operation": "optimizer-stage-settings",
        "stage": stage.stage_name,
        "path": str(destination),
        "manifest_payload_sha256": document["manifest_payload_sha256"],
        "route_count": len(inventory.routes),
        "checkpoint_gaussians": inventory.initial_count,
    }


class OptimizerArtifactError(RuntimeError):
    """Raised when Optimizer provenance cannot be validated and sealed."""


_HASH_CACHE: dict[tuple[str, int, int, int, int, int], str] = {}


def _stat_key(path: Path) -> tuple[str, int, int, int, int, int]:
    resolved = path.resolve()
    stat = resolved.stat()
    return (
        str(resolved),
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )


def _cached_sha256(path: Path) -> str:
    key = _stat_key(path)
    digest = _HASH_CACHE.get(key)
    if digest is None:
        digest = sha256(path)
        if _stat_key(path) != key:
            raise OptimizerArtifactError(f"file changed while hashing: {path}")
        _HASH_CACHE[key] = digest
    return digest


def _array_record(path: Path, *, expected_count: int) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise OptimizerArtifactError(f"missing or unsafe array: {path}")
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.ndim < 1 or int(values.shape[0]) != expected_count:
        raise OptimizerArtifactError(
            f"array cardinality mismatch: {path}: {values.shape} != {expected_count}"
        )
    return {
        "path": str(path.resolve()),
        "shape": [int(value) for value in values.shape],
        "sha256": _cached_sha256(path),
    }


def _file_record(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise OptimizerArtifactError(f"missing or unsafe file: {path}")
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": _cached_sha256(path),
    }


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value
