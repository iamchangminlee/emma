"""Build the historical zero-child pass-through topology.

The paired ablation starts from the exact qualified Full warmup checkpoint.
It changes only adaptive child birth: the checkpoint is copied byte-for-byte,
the selected-parent vector is empty, and downstream routes use identity
lineage.  No parent-selection or child-allocation metric is fabricated.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Any, Mapping

import numpy as np

from emma.algorithms.topology_lineage import derive_topology_lineage
from emma.optimization.process import sha256


class NoAdaptiveSubdivisionError(RuntimeError):
    """Raised when an identity topology cannot be published safely."""


def _write_json_exclusive(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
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
                raise NoAdaptiveSubdivisionError(f"short write: {path}")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def build_pass_through_topology(
    *,
    warmup_checkpoint: Path,
    warmup_root_lineage: Path,
    checkpoint: Path,
    summary: Path,
    selected_parents: Path,
    parent_lineage: Path,
    root_lineage: Path,
    lineage_slot: Path,
    topology_manifest: Path,
    contract_fields: Mapping[str, Any],
) -> dict[str, Any]:
    """Publish a byte-identical checkpoint and identity route lineage."""

    warmup_checkpoint = warmup_checkpoint.resolve()
    warmup_root_lineage = warmup_root_lineage.resolve()
    for source in (warmup_checkpoint, warmup_root_lineage):
        if not source.is_file() or source.is_symlink():
            raise NoAdaptiveSubdivisionError(
                f"missing or unsafe zero-child source: {source}"
            )
    outputs = (
        checkpoint,
        summary,
        selected_parents,
        parent_lineage,
        root_lineage,
        lineage_slot,
        topology_manifest,
    )
    if any(os.path.lexists(path) for path in outputs):
        raise NoAdaptiveSubdivisionError("zero-child output already exists")

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with warmup_checkpoint.open("rb") as source, checkpoint.open("xb") as target:
        shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
        target.flush()
        os.fsync(target.fileno())
    if sha256(checkpoint) != sha256(warmup_checkpoint):
        raise NoAdaptiveSubdivisionError(
            "zero-child checkpoint is not byte-identical to Full warmup"
        )

    derive_topology_lineage(
        source_checkpoint=warmup_checkpoint,
        checkpoint=checkpoint,
        lineage_path=parent_lineage,
        manifest_path=topology_manifest,
        require_identity=True,
    )
    topology = json.loads(topology_manifest.read_text(encoding="utf-8"))
    topology.update(
        {
            "operation": "pass_through",
            "child_generation": False,
            "selected_parents": 0,
            "appended_gaussians": 0,
            **dict(contract_fields),
        }
    )
    topology_manifest.write_text(
        json.dumps(topology, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    parent = np.load(parent_lineage, allow_pickle=False)
    warmup_root = np.load(warmup_root_lineage, allow_pickle=False)
    if parent.dtype != np.int64 or warmup_root.dtype != np.int64:
        raise NoAdaptiveSubdivisionError("pass-through lineage arrays must be int64")
    if parent.shape != warmup_root.shape:
        raise NoAdaptiveSubdivisionError(
            "warmup root lineage does not match the pass-through checkpoint"
        )
    count = int(parent.size)
    if not np.array_equal(parent, np.arange(count, dtype=np.int64)):
        raise NoAdaptiveSubdivisionError("pass-through lineage is not identity")

    selected_parents.parent.mkdir(parents=True, exist_ok=True)
    np.save(selected_parents, np.empty((0,), dtype=np.int64), allow_pickle=False)
    np.save(root_lineage, warmup_root, allow_pickle=False)
    np.save(lineage_slot, np.full((count,), -1, dtype=np.int64), allow_pickle=False)

    warmup_digest = sha256(warmup_checkpoint)
    document = {
        "schema_version": 1,
        "operation": "pass_through",
        "child_generation": False,
        "selected_parents": 0,
        "appended_gaussians": 0,
        "input_gaussians": count,
        "output_gaussians": count,
        "warmup_checkpoint_sha256": warmup_digest,
        "checkpoint_sha256": sha256(checkpoint),
        **dict(contract_fields),
    }
    _write_json_exclusive(summary, document)
    return document


def build_zero_child_topology(
    *,
    warmup_checkpoint: Path,
    warmup_root_lineage: Path,
    checkpoint: Path,
    summary: Path,
    selected_parents: Path,
    parent_lineage: Path,
    root_lineage: Path,
    lineage_slot: Path,
    topology_manifest: Path,
) -> dict[str, Any]:
    """Publish the paired Full-warmup no-adaptive-subdivision topology."""

    return build_pass_through_topology(
        warmup_checkpoint=warmup_checkpoint,
        warmup_root_lineage=warmup_root_lineage,
        checkpoint=checkpoint,
        summary=summary,
        selected_parents=selected_parents,
        parent_lineage=parent_lineage,
        root_lineage=root_lineage,
        lineage_slot=lineage_slot,
        topology_manifest=topology_manifest,
        contract_fields={
            "paired_full_warmup": True,
            "adaptive_subdivision": False,
        },
    )


__all__ = [
    "NoAdaptiveSubdivisionError",
    "build_pass_through_topology",
    "build_zero_child_topology",
]
