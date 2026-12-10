"""Materialize the historical no-editability-maps route view.

The signed native map remains unchanged.  This optimization-local view copies
every non-editability artifact byte-for-byte and replaces only four spatial
assignments with their identity-gate constants.  Regular files are used in
place of the legacy symlink view so the result root is self-contained.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from emma.optimization.process import sha256


MANIFEST_NAME = "no_editability_maps_manifest.json"
OVERRIDES = {
    "gaussian_tgt_geo.npy": 1.0,
    "gaussian_tgt_app.npy": 1.0,
    "gaussian_src_pres.npy": 0.0,
    "gaussian_uncertain_region.npy": 0.0,
}


class NoEditabilityMapsError(RuntimeError):
    """Raised when the isolated route view is incomplete or ambiguous."""


def route_view_outputs(source_dir: Path, output_dir: Path) -> tuple[Path, ...]:
    """Return the complete deterministic output inventory for one route view."""

    if not source_dir.is_dir() or source_dir.is_symlink():
        raise NoEditabilityMapsError(
            f"missing or unsafe canonical route directory: {source_dir}"
        )
    entries = sorted(source_dir.iterdir(), key=lambda path: path.name)
    if not entries or any(not path.is_file() or path.is_symlink() for path in entries):
        raise NoEditabilityMapsError(
            "canonical route view must contain only regular files"
        )
    names = [path.name for path in entries]
    missing = sorted(set(OVERRIDES) - set(names))
    if missing:
        raise NoEditabilityMapsError(
            f"canonical route view is missing editability maps: {missing}"
        )
    if MANIFEST_NAME in names:
        raise NoEditabilityMapsError(
            f"canonical route view already contains {MANIFEST_NAME}"
        )
    return tuple(output_dir / name for name in (*names, MANIFEST_NAME))


def materialize_route_view(
    *, source_dir: Path, output_dir: Path
) -> dict[str, Any]:
    """Create one self-contained all-one/all-zero optimization route view."""

    source_dir = source_dir.resolve()
    output_dir = output_dir.resolve()
    if source_dir == output_dir:
        raise NoEditabilityMapsError("source and output route directories match")
    outputs = route_view_outputs(source_dir, output_dir)
    if output_dir.exists() or any(os.path.lexists(path) for path in outputs):
        raise NoEditabilityMapsError(
            f"no-editability route output already exists: {output_dir}"
        )
    output_dir.mkdir(parents=True)

    records: dict[str, dict[str, Any]] = {}
    for source in sorted(source_dir.iterdir(), key=lambda path: path.name):
        target = output_dir / source.name
        source_digest = sha256(source)
        if source.name in OVERRIDES:
            source_array = np.load(source, allow_pickle=False)
            if source_array.size == 0 or not np.issubdtype(
                source_array.dtype, np.number
            ):
                raise NoEditabilityMapsError(
                    f"invalid editability route: {source}"
                )
            constant = OVERRIDES[source.name]
            np.save(
                target,
                np.full(source_array.shape, constant, dtype=np.float32),
                allow_pickle=False,
            )
            records[source.name] = {
                "operation": "constant_override",
                "constant": constant,
                "shape": [int(value) for value in source_array.shape],
                "dtype": "float32",
                "source_sha256": source_digest,
                "output_sha256": sha256(target),
            }
        else:
            with source.open("rb") as input_stream, target.open("xb") as output_stream:
                shutil.copyfileobj(
                    input_stream, output_stream, length=4 * 1024 * 1024
                )
                output_stream.flush()
                os.fsync(output_stream.fileno())
            if sha256(target) != source_digest:
                raise NoEditabilityMapsError(
                    f"route copy is not byte-identical: {source.name}"
                )
            records[source.name] = {
                "operation": "byte_copy",
                "source_sha256": source_digest,
                "output_sha256": source_digest,
            }

    document = {
        "schema_version": 1,
        "kind": "emms.no-editability-maps-route-view",
        "ablation": "no_editability_maps",
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "policy": {
            "target_geometry": "all_one",
            "target_appearance": "all_one",
            "source_preservation": "all_zero",
            "uncertain_attenuation": "all_zero",
        },
        "gradient_modulation_enabled": True,
        "animation_preservation_enabled": True,
        "files": records,
    }
    (output_dir / MANIFEST_NAME).write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return document


__all__ = [
    "MANIFEST_NAME",
    "NoEditabilityMapsError",
    "OVERRIDES",
    "materialize_route_view",
    "route_view_outputs",
]
