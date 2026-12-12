"""Verify each fitting pass and save its effective settings before launching CUDA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from emma.algorithms.morphing.routes.materialize import checkpoint_count
from emma.optimization.process import GA_ROOT, sha256
from emma.optimization.settings import SOURCE_PRIORS
from emma.runtime.integrity import fingerprint, write_exclusive


def publish_settings(path: Path, settings: dict, inputs, routes) -> None:
    initial = Path(settings["checkpoint"])
    for source in (initial, inputs.checkpoint, inputs.source_scene, inputs.flame_motion_source):
        if source.is_symlink() or not source.exists():
            raise OptimizerArtifactError(f"missing or unsafe fitting input: {source}")
    count = checkpoint_count(initial)
    priors = {}
    if settings["stage"] in ("warmup", "joint"):
        source_count = checkpoint_count(inputs.checkpoint)
        if inputs.distribution_prior_dir.is_symlink():
            raise OptimizerArtifactError("unsafe distribution prior directory")
        priors = {
            name: _array_record(inputs.distribution_prior_dir / filename, expected_count=source_count)
            for name, filename in SOURCE_PRIORS.items()
        }
    document = {
        "schema_version": 1,
        "settings": settings,
        "routes": {name: _array_record(file, expected_count=count) for name, file in routes.items()},
        "priors": priors,
        "inputs": [_file_record(file) for file in (
            inputs.target_param, inputs.target_obj, inputs.target_front,
            inputs.front_camera, inputs.neutral_motion, inputs.side_motion, GA_ROOT / "optimize_character.py",
        )],
    }
    document["manifest_payload_sha256"] = fingerprint(document)
    path.parent.mkdir(parents=True, exist_ok=False)
    write_exclusive(path, json.dumps(document, indent=2).encode())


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
