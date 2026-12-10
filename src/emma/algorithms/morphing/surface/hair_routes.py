"""Materialize the frozen Full V11 hair-to-skin family route overrides."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


SCHEMA_VERSION = 2
ROUTE_FILES = {
    "src_pres": "gaussian_src_pres.npy",
    "geo_edit": "gaussian_geo_edit.npy",
    "app_edit": "gaussian_app_edit.npy",
    "opacity_edit": "gaussian_opacity_edit.npy",
    "scale_expand": "gaussian_scale_expand.npy",
    "scale_shrink": "gaussian_scale_shrink.npy",
}


class HairRoutesError(RuntimeError):
    """Raised when hair-family lineage violates the frozen route contract."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_model(path: Path) -> tuple[list[Any], int]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, (tuple, list)) or len(payload) != 2:
        raise HairRoutesError(f"Unsupported checkpoint: {path}")
    model, iteration = payload
    if not isinstance(model, (tuple, list)) or len(model) < 7:
        raise HairRoutesError(f"Unsupported Gaussian capture: {path}")
    return list(model), int(iteration)


def inherited_hair2skin_mask(
    *,
    route_dir: Path,
    parent_indices_path: Path,
    total_count: int,
    children_per_parent: int,
) -> tuple[np.ndarray, dict[str, object]]:
    """Reconstruct family membership exactly as the approved V11 builder."""

    base = (
        np.load(route_dir / "gaussian_hair2skin.npy")
        .astype(np.float32)
        .reshape(-1)
    )
    base_mask = base >= 0.5
    parents = np.load(parent_indices_path).astype(np.int64).reshape(-1)
    if base.size == total_count:
        return base_mask.copy(), {
            "mode": "materialized_full_route",
            "base_count": int(base.size),
            "old_count": int(total_count),
            "parent_count": int(parents.size),
            "appended_count": 0,
            "base_hair2skin": int(base_mask.sum()),
            "family_hair2skin": int(base_mask.sum()),
        }

    appended_count = parents.size * (children_per_parent - 1)
    old_count = total_count - appended_count
    if old_count < base.size:
        raise HairRoutesError(
            f"Old checkpoint N={old_count} is smaller than route N={base.size}"
        )
    if parents.size and (parents.min() < 0 or parents.max() >= old_count):
        raise HairRoutesError(
            "Parent indices do not match the pre-replacement checkpoint"
        )

    old_mask = np.zeros(old_count, dtype=bool)
    old_mask[: base.size] = base_mask
    child_mask = np.tile(old_mask[parents], children_per_parent - 1)
    full_mask = np.concatenate([old_mask, child_mask])
    if full_mask.size != total_count:
        raise HairRoutesError(
            f"Expected N={total_count}, built N={full_mask.size}"
        )
    return full_mask, {
        "mode": "fixed_family_reconstruction",
        "base_count": int(base.size),
        "old_count": int(old_count),
        "parent_count": int(parents.size),
        "appended_count": int(appended_count),
        "base_hair2skin": int(base_mask.sum()),
        "family_hair2skin": int(full_mask.sum()),
    }


def _save_routes(output_dir: Path, values: dict[str, np.ndarray]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "gaussian_tgt_app.npy").unlink(missing_ok=True)
    for name, filename in ROUTE_FILES.items():
        np.save(output_dir / filename, values[name].astype(np.float32))


def _generated_route_hashes(output_dir: Path) -> dict[str, str]:
    hashes: dict[str, str] = {
        "family_mask": _sha256_file(output_dir / "hair2skin_family_mask.npy")
    }
    for stage in ("appearance_routes", "surface_routes"):
        stage_dir = output_dir / stage
        stale_target = stage_dir / "gaussian_tgt_app.npy"
        if stale_target.exists():
            raise HairRoutesError(
                f"Unexpected target-appearance override: {stale_target}"
            )
        for route_name, filename in ROUTE_FILES.items():
            hashes[f"{stage}/{route_name}"] = _sha256_file(stage_dir / filename)
    return hashes


def build_hair_routes(
    *,
    checkpoint: Path,
    route_dir: Path,
    parent_indices: Path,
    output_dir: Path,
    children_per_parent: int = 64,
    minimum_family_count: int = 64,
) -> dict[str, Any]:
    """Build the approved appearance and surface route artifacts."""

    checkpoint = checkpoint.resolve()
    route_dir = route_dir.resolve()
    parent_indices = parent_indices.resolve()
    output_dir = output_dir.resolve()
    model, iteration = _checkpoint_model(checkpoint)
    opacity = model[6]
    if not torch.is_tensor(opacity) or opacity.ndim != 2:
        raise HairRoutesError(
            "Gaussian opacity tensor was not found at capture index 6"
        )

    mask, lineage = inherited_hair2skin_mask(
        route_dir=route_dir,
        parent_indices_path=parent_indices,
        total_count=int(opacity.shape[0]),
        children_per_parent=int(children_per_parent),
    )
    family = mask.astype(np.float32)
    zero = np.zeros_like(family)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "hair2skin_family_mask.npy", mask.astype(np.uint8))

    _save_routes(
        output_dir / "appearance_routes",
        {
            "src_pres": zero,
            "geo_edit": zero,
            "app_edit": family,
            "opacity_edit": family,
            "scale_expand": zero,
            "scale_shrink": zero,
        },
    )
    _save_routes(
        output_dir / "surface_routes",
        {
            "src_pres": zero,
            "geo_edit": family,
            "app_edit": family,
            "opacity_edit": family,
            "scale_expand": family,
            "scale_shrink": family,
        },
    )

    family_count = int(mask.sum())
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source_checkpoint": str(checkpoint),
        "route_dir": str(route_dir),
        "parent_indices": str(parent_indices),
        "input_sha256": {
            "source_checkpoint": _sha256_file(checkpoint),
            "hair2skin_route": _sha256_file(
                route_dir / "gaussian_hair2skin.npy"
            ),
            "parent_indices": _sha256_file(parent_indices),
        },
        "children_per_parent": (
            None
            if lineage.get("mode") == "materialized_full_route"
            else int(children_per_parent)
        ),
        "iteration": iteration,
        "num_gaussians": int(opacity.shape[0]),
        "family_count": family_count,
        "family_fraction": float(family.mean()),
        "minimum_family_count": int(minimum_family_count),
        "decision": (
            "apply" if family_count >= minimum_family_count else "skip"
        ),
        "lineage": lineage,
        "generated_sha256": _generated_route_hashes(output_dir),
        "policy": {
            "target_appearance": (
                "do not replace compute-map tgt_app; appearance uses family image "
                "ownership and surface uses unmasked mesh RGB with family-gated gradients"
            ),
            "appearance": (
                "only the inherited hair2skin family updates SH0 and opacity"
            ),
            "normal_snap": (
                "only inherited hair2skin family members within the configured "
                "face-scale-normalized surface distance are snapped; farther "
                "members keep their local position"
            ),
            "surface": (
                "only inherited hair2skin family updates scale, rotation, SH0, and opacity; xyz stays frozen"
            ),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--route-dir", type=Path, required=True)
    parser.add_argument("--parent-indices", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--children-per-parent", type=int, default=64)
    parser.add_argument("--minimum-family-count", type=int, default=64)
    arguments = parser.parse_args(argv)
    summary = build_hair_routes(
        checkpoint=arguments.checkpoint,
        route_dir=arguments.route_dir,
        parent_indices=arguments.parent_indices,
        output_dir=arguments.output_dir,
        children_per_parent=arguments.children_per_parent,
        minimum_family_count=arguments.minimum_family_count,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "HairRoutesError",
    "ROUTE_FILES",
    "build_hair_routes",
    "inherited_hair2skin_mask",
    "main",
]
