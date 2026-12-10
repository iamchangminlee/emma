"""Derive and verify append-only Gaussian topology lineage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


class TopologyLineageError(RuntimeError):
    """Raised when checkpoint topology or persistent prefixes do not match."""


_PERSISTENT_PREFIX_FIELDS = {
    1: "xyz",
    2: "features_dc",
    3: "features_rest",
    4: "scaling",
    5: "rotation",
    6: "opacity",
    7: "binding",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_capture(payload: object) -> object:
    return payload[0] if isinstance(payload, tuple) and len(payload) == 2 else payload


def _gaussian_count(payload: object, path: Path) -> int:
    capture = _checkpoint_capture(payload)
    if not isinstance(capture, (tuple, list)) or len(capture) < 2:
        raise TopologyLineageError(
            f"Unsupported Gaussian checkpoint payload: {path}"
        )
    xyz = capture[1]
    if (
        not hasattr(xyz, "shape")
        or len(xyz.shape) != 2
        or int(xyz.shape[1]) != 3
    ):
        raise TopologyLineageError(
            f"Checkpoint does not contain captured XYZ at index 1: {path}"
        )
    return int(xyz.shape[0])


def derive_topology_lineage(
    *,
    source_checkpoint: Path,
    checkpoint: Path,
    lineage_path: Path,
    manifest_path: Path,
    require_identity: bool = False,
) -> dict[str, Any]:
    """Verify a preserved source prefix and write its explicit lineage."""

    source_checkpoint = source_checkpoint.resolve()
    checkpoint = checkpoint.resolve()
    lineage_path = lineage_path.resolve()
    manifest_path = manifest_path.resolve()
    source_payload = torch.load(
        source_checkpoint, map_location="cpu", weights_only=False
    )
    output_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source_count = _gaussian_count(source_payload, source_checkpoint)
    output_count = _gaussian_count(output_payload, checkpoint)
    if require_identity and output_count != source_count:
        raise TopologyLineageError(
            f"Identity topology mismatch: source N={source_count}, "
            f"output N={output_count}"
        )
    if not require_identity and output_count < source_count:
        raise TopologyLineageError(
            f"Support birth topology mismatch: source N={source_count}, "
            f"output N={output_count}"
        )
    support_count = output_count - source_count

    source_capture = _checkpoint_capture(source_payload)
    output_capture = _checkpoint_capture(output_payload)
    if not isinstance(source_capture, (tuple, list)) or not isinstance(
        output_capture, (tuple, list)
    ):
        raise TopologyLineageError(
            "Unsupported checkpoint payload for support lineage verification"
        )
    if len(output_capture) < len(source_capture):
        raise TopologyLineageError(
            "Output checkpoint capture is shorter than source capture"
        )

    verified_prefix_fields: list[int] = []
    for index, field_name in _PERSISTENT_PREFIX_FIELDS.items():
        if index >= len(source_capture) or index >= len(output_capture):
            raise TopologyLineageError(
                "Checkpoint capture is missing persistent Gaussian field "
                f"{field_name} at index {index}"
            )
        source_value = source_capture[index]
        output_value = output_capture[index]
        if (
            not torch.is_tensor(source_value)
            or not torch.is_tensor(output_value)
            or source_value.ndim == 0
            or output_value.ndim != source_value.ndim
            or int(source_value.shape[0]) != source_count
            or int(output_value.shape[0]) != output_count
            or tuple(output_value.shape[1:]) != tuple(source_value.shape[1:])
        ):
            raise TopologyLineageError(
                f"Support birth changed {field_name} layout at capture index "
                f"{index}: source={getattr(source_value, 'shape', None)}, "
                f"output={getattr(output_value, 'shape', None)}"
            )
        if not torch.equal(source_value, output_value[:source_count]):
            raise TopologyLineageError(
                f"Support birth reordered or modified source {field_name} "
                f"at capture index {index}"
            )
        verified_prefix_fields.append(index)

    lineage = np.concatenate(
        (
            np.arange(source_count, dtype=np.int64),
            np.full(support_count, -1, dtype=np.int64),
        )
    )
    lineage_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(lineage_path, lineage, allow_pickle=False)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "operation": "identity" if require_identity else "append_support",
        "identity_required": bool(require_identity),
        "source_checkpoint": str(source_checkpoint),
        "source_checkpoint_sha256": _sha256_file(source_checkpoint),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256_file(checkpoint),
        "source_gaussians": source_count,
        "support_gaussians": support_count,
        "output_gaussians": output_count,
        "topology_equation": (
            f"{output_count} = {source_count} + {support_count}"
        ),
        "order": (
            "source identity"
            if require_identity
            else "source-prefix identity, then support birth"
        ),
        "source_prefix_identity_verified": True,
        "verified_prefix_tensor_indices": verified_prefix_fields,
        "verified_prefix_fields": [
            _PERSISTENT_PREFIX_FIELDS[index]
            for index in verified_prefix_fields
        ],
        "verified_prefix_tensor_count": len(verified_prefix_fields),
        "lineage": str(lineage_path),
        "lineage_sha256": _sha256_file(lineage_path),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--require-identity", action="store_true")
    arguments = parser.parse_args(argv)
    manifest = derive_topology_lineage(
        source_checkpoint=arguments.source_checkpoint,
        checkpoint=arguments.checkpoint,
        lineage_path=arguments.lineage,
        manifest_path=arguments.manifest,
        require_identity=arguments.require_identity,
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "TopologyLineageError",
    "derive_topology_lineage",
    "main",
]
