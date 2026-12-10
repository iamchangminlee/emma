"""Snap selected hair-to-skin Gaussian families onto the local surface plane.

This is a direct port of the approved Full V11 ``normal-snap`` operation.  The
checkpoint layout, tensor operation order and JSON summary schema are kept
stable deliberately: this module changes code ownership, not the algorithm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


SCHEMA_VERSION = 2


class HairNormalSnapError(RuntimeError):
    """Raised when an input violates the frozen Gaussian checkpoint contract."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_checkpoint(checkpoint: Path) -> tuple[list[Any], int]:
    # The checkpoint is an explicit, SHA-bound scientific input.  Preserve its
    # stored device exactly, as the approved implementation did.
    payload = torch.load(checkpoint, weights_only=False)
    if not isinstance(payload, (tuple, list)) or len(payload) != 2:
        raise HairNormalSnapError(f"Unsupported checkpoint: {checkpoint}")
    model, iteration = payload
    if not isinstance(model, (tuple, list)) or len(model) < 7:
        raise HairNormalSnapError(f"Unsupported Gaussian capture: {checkpoint}")
    return list(model), int(iteration)


def snap_hair_family_normal(
    *,
    checkpoint: Path,
    family_mask_path: Path,
    output_checkpoint: Path,
    summary_path: Path,
    normal_axis: int = 1,
    normal_value: float = 0.0,
    max_abs_normal_distance: float = -1.0,
) -> dict[str, Any]:
    """Apply the frozen Full V11 normal snap and write its checkpoint receipt."""

    checkpoint = checkpoint.resolve()
    family_mask_path = family_mask_path.resolve()
    output_checkpoint = output_checkpoint.resolve()
    summary_path = summary_path.resolve()

    model, iteration = _load_checkpoint(checkpoint)
    xyz = model[1]
    if not torch.is_tensor(xyz) or xyz.ndim != 2 or xyz.shape[1] != 3:
        raise HairNormalSnapError(
            "Gaussian local xyz tensor was not found at capture index 1"
        )

    mask_np = np.load(family_mask_path).astype(bool).reshape(-1)
    if mask_np.size != xyz.shape[0]:
        raise HairNormalSnapError(
            f"Family mask N={mask_np.size} does not match checkpoint N={xyz.shape[0]}"
        )
    if not 0 <= normal_axis < 3:
        raise ValueError(f"normal_axis must be in [0, 2], got {normal_axis}")

    family_mask = torch.from_numpy(mask_np).to(device=xyz.device)
    changed_xyz = xyz.detach().clone()
    before_family_normal = changed_xyz[family_mask, normal_axis].clone()
    normal_distance = (changed_xyz[:, normal_axis] - normal_value).abs()
    if max_abs_normal_distance < 0.0:
        snap_mask = family_mask
        summary_max_abs_normal_distance: float | None = None
    else:
        snap_mask = family_mask & (
            normal_distance <= max_abs_normal_distance
        )
        summary_max_abs_normal_distance = float(max_abs_normal_distance)
    skipped_far_mask = family_mask & ~snap_mask
    changed_xyz[snap_mask, normal_axis] = normal_value
    model[1] = changed_xyz

    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save((tuple(model), iteration), output_checkpoint)

    tangent_axes = [axis for axis in range(3) if axis != normal_axis]
    outside_equal = torch.equal(changed_xyz[~family_mask], xyz[~family_mask])
    skipped_far_equal = torch.equal(
        changed_xyz[skipped_far_mask], xyz[skipped_far_mask]
    )
    tangent_equal = torch.equal(
        changed_xyz[family_mask][:, tangent_axes],
        xyz[family_mask][:, tangent_axes],
    )
    after_snapped_normal = changed_xyz[snap_mask, normal_axis]

    family_abs = (before_family_normal - normal_value).abs()
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": _sha256_file(checkpoint),
        "output_checkpoint": str(output_checkpoint),
        "output_checkpoint_sha256": _sha256_file(output_checkpoint),
        "family_mask": str(family_mask_path),
        "family_mask_sha256": _sha256_file(family_mask_path),
        "iteration": iteration,
        "num_gaussians": int(xyz.shape[0]),
        "family_count": int(family_mask.sum().item()),
        "snapped_count": int(snap_mask.sum().item()),
        "skipped_far_count": int(skipped_far_mask.sum().item()),
        "normal_axis": int(normal_axis),
        "normal_value": float(normal_value),
        "max_abs_normal_distance": summary_max_abs_normal_distance,
        "before_abs_mean": (
            float(family_abs.mean().item()) if family_abs.numel() else 0.0
        ),
        "before_abs_max": (
            float(family_abs.max().item()) if family_abs.numel() else 0.0
        ),
        "after_snapped_abs_max": (
            float((after_snapped_normal - normal_value).abs().max().item())
            if after_snapped_normal.numel()
            else 0.0
        ),
        "outside_xyz_bitwise_unchanged": bool(outside_equal),
        "skipped_far_xyz_bitwise_unchanged": bool(skipped_far_equal),
        "family_tangent_xyz_bitwise_unchanged": bool(tangent_equal),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--family-mask", type=Path, required=True)
    parser.add_argument("--output-checkpoint", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--normal-axis", type=int, default=1)
    parser.add_argument("--normal-value", type=float, default=0.0)
    parser.add_argument(
        "--max-abs-normal-distance",
        type=float,
        default=-1.0,
        help=(
            "Snap only family members within this face-scale-normalized local "
            "normal distance. Negative preserves the legacy all-family policy."
        ),
    )
    arguments = parser.parse_args(argv)
    summary = snap_hair_family_normal(
        checkpoint=arguments.checkpoint,
        family_mask_path=arguments.family_mask,
        output_checkpoint=arguments.output_checkpoint,
        summary_path=arguments.summary,
        normal_axis=arguments.normal_axis,
        normal_value=arguments.normal_value,
        max_abs_normal_distance=arguments.max_abs_normal_distance,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "HairNormalSnapError",
    "SCHEMA_VERSION",
    "main",
    "snap_hair_family_normal",
]
