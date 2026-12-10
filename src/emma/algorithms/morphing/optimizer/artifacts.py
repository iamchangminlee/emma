"""Authenticate RouteCore inputs and publish a compact launch recipe."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from emma.algorithms.morphing.optimizer.command import RouteCoreStage
from emma.optimization.process import GA_ROOT, sha256
from emma.runtime.integrity import fingerprint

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

_RENDERING_MODULES = (
    "camera_geometry.py",
    "flame.py",
    "model.py",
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

    morphing = Path(__file__).resolve().parents[1]
    algorithms = morphing.parent
    sources = {
        *(morphing / "optimizer").rglob("*.py"),
        *(morphing / "objectives").rglob("*.py"),
        algorithms / "editability" / "source" / "hair_render.py",
    }
    rendering = algorithms.parent / "rendering"
    sources.update(rendering / name for name in _RENDERING_MODULES)
    return tuple(sorted(path.resolve() for path in sources))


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


class RouteCoreArtifactError(RuntimeError):
    """Raised when RouteCore provenance cannot be validated and sealed."""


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
            raise RouteCoreArtifactError(f"file changed while hashing: {path}")
        _HASH_CACHE[key] = digest
    return digest


def _function_ast_sha256(path: Path, symbol: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    matches = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == symbol
    ]
    if len(matches) != 1:
        raise RouteCoreArtifactError(
            f"expected one top-level function {symbol!r} in {path}"
        )
    payload = ast.dump(matches[0], include_attributes=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _function_closure_ast_sha256(path: Path, symbols: list[str]) -> str:
    payload = "\n".join(
        ast.dump(
            next(
                node
                for node in ast.parse(
                    path.read_text(encoding="utf-8"), filename=str(path)
                ).body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == symbol
            ),
            include_attributes=False,
        )
        for symbol in symbols
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _checkpoint_count(path: Path) -> int:
    try:
        payload = torch.load(
            path,
            map_location="cpu",
            mmap=True,
            weights_only=False,
        )
    except TypeError:
        payload = torch.load(path, map_location="cpu", mmap=True)
    except RuntimeError:
        try:
            payload = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            payload = torch.load(path, map_location="cpu")
    capture = payload[0] if isinstance(payload, tuple) and len(payload) == 2 else payload
    if not isinstance(capture, (tuple, list)) or len(capture) < 2:
        raise RouteCoreArtifactError(f"unsupported checkpoint payload: {path}")
    xyz = capture[1]
    if not hasattr(xyz, "shape") or tuple(xyz.shape[1:]) != (3,):
        raise RouteCoreArtifactError(f"checkpoint has no captured XYZ: {path}")
    return int(xyz.shape[0])


def _array_record(path: Path, *, expected_count: int) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise RouteCoreArtifactError(f"missing or unsafe array: {path}")
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.ndim < 1 or int(values.shape[0]) != expected_count:
        raise RouteCoreArtifactError(
            f"array cardinality mismatch: {path}: {values.shape} != {expected_count}"
        )
    return {
        "path": str(path.resolve()),
        "shape": [int(value) for value in values.shape],
        "sha256": _cached_sha256(path),
    }


def _file_record(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise RouteCoreArtifactError(f"missing or unsafe file: {path}")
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


def _write_exclusive(path: Path, document: dict[str, Any]) -> None:
    payload = dict(document)
    payload["manifest_payload_sha256"] = fingerprint(payload)
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
        0o444,
    )
    try:
        view = memoryview(encoded)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise RouteCoreArtifactError(f"short recipe write: {path}")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
