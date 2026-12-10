"""Materialize complete checkpoint-length optimizer routes through lineage."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
from pathlib import Path
from typing import Any

import numpy as np
import torch


class RouteMaterializerError(RuntimeError):
    """Raised when route topology or artifact cardinality is invalid."""


ROUTE_OVERRIDE_FILENAMES = {
    "src_pres": "gaussian_src_pres.npy",
    "tgt_geo": "gaussian_tgt_geo.npy",
    "tgt_app": "gaussian_tgt_app.npy",
    "surf_cover": "gaussian_surf_cover.npy",
    "hair": "gaussian_hair.npy",
    "hair2skin": "gaussian_hair2skin.npy",
    "geo_edit": "gaussian_geo_edit.npy",
    "app_edit": "gaussian_app_edit.npy",
    "opacity_edit": "gaussian_opacity_edit.npy",
    "source_alpha_preserve": "gaussian_source_alpha_preserve.npy",
    "transport_mask": "gaussian_splat_transport_mask.npy",
    "transport_target": "gaussian_splat_transport_target_local.npy",
    "scale_expand": "gaussian_scale_expand.npy",
    "scale_shrink": "gaussian_scale_shrink.npy",
}

SUPPORT_ROUTE_DEFAULTS = {
    "src_pres": 0.0,
    "tgt_geo": 1.0,
    "tgt_app": 1.0,
    "surf_cover": 0.0,
    "hair": 0.0,
    "hair2skin": 0.0,
    "geo_edit": 1.0,
    "app_edit": 1.0,
    "opacity_edit": 1.0,
    "source_alpha_preserve": 0.0,
    "transport_mask": 0.0,
    "transport_target": 0.0,
    "scale_expand": 0.0,
    "scale_shrink": 0.0,
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_gaussian_count(path: Path) -> int:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    capture = payload[0] if isinstance(payload, tuple) and len(payload) == 2 else payload
    if not isinstance(capture, (tuple, list)) or len(capture) < 2:
        raise RouteMaterializerError(
            f"Unsupported Gaussian checkpoint payload: {path}"
        )
    xyz = capture[1]
    if (
        not hasattr(xyz, "shape")
        or len(xyz.shape) != 2
        or int(xyz.shape[1]) != 3
    ):
        raise RouteMaterializerError(
            f"Checkpoint does not contain captured XYZ at index 1: {path}"
        )
    return int(xyz.shape[0])


def _load_index_vector(path: Path, label: str) -> np.ndarray:
    values = np.load(path, allow_pickle=False)
    if values.ndim != 1 or values.dtype.kind not in "iu":
        raise RouteMaterializerError(
            f"{label} must be a one-dimensional integer array: {path} has "
            f"shape={values.shape}, dtype={values.dtype}"
        )
    return values.astype(np.int64, copy=False)


def _base_route_paths(
    route_dir: Path, control_dir: Path, scale_dir: Path
) -> dict[str, Path]:
    return {
        "src_pres": route_dir / "gaussian_src_pres.npy",
        "tgt_geo": route_dir / "gaussian_tgt_geo.npy",
        "tgt_app": route_dir / "gaussian_tgt_app.npy",
        "surf_cover": route_dir / "gaussian_surf_cover.npy",
        "hair": route_dir / "gaussian_hair.npy",
        "hair2skin": route_dir / "gaussian_hair2skin.npy",
        "geo_edit": control_dir / "gaussian_source_anchor_geo_edit.npy",
        "app_edit": control_dir / "gaussian_source_anchor_app_edit.npy",
        "opacity_edit": control_dir / "gaussian_source_anchor_opacity_edit.npy",
        "source_alpha_preserve": control_dir / "gaussian_source_alpha_preserve.npy",
        "transport_mask": control_dir / "gaussian_splat_transport_mask.npy",
        "transport_target": control_dir
        / "gaussian_splat_transport_target_local.npy",
        "scale_expand": scale_dir / "gaussian_scale_expand.npy",
        "scale_shrink": scale_dir / "gaussian_scale_shrink.npy",
    }


def _collect_sources(
    *,
    route_dir: Path | None,
    control_dir: Path | None,
    scale_dir: Path | None,
    source_override_dir: Path | None,
) -> dict[str, Path]:
    if source_override_dir is not None:
        if any(value is not None for value in (route_dir, control_dir, scale_dir)):
            raise RouteMaterializerError(
                "source_override_dir cannot be combined with base route directories"
            )
        sources = {
            filename: source_override_dir / filename
            for filename in ROUTE_OVERRIDE_FILENAMES.values()
        }
    else:
        if any(value is None for value in (route_dir, control_dir, scale_dir)):
            raise RouteMaterializerError(
                "base materialization requires route, control, and scale directories"
            )
        logical = _base_route_paths(
            route_dir=route_dir,  # type: ignore[arg-type]
            control_dir=control_dir,  # type: ignore[arg-type]
            scale_dir=scale_dir,  # type: ignore[arg-type]
        )
        sources = {
            filename: logical[name]
            for name, filename in ROUTE_OVERRIDE_FILENAMES.items()
        }
    missing = [name for name, path in sources.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Source route fileset is incomplete: " + ", ".join(sorted(missing))
        )
    return sources


def _support_default(filename: str) -> float:
    defaults = {
        ROUTE_OVERRIDE_FILENAMES[name]: value
        for name, value in SUPPORT_ROUTE_DEFAULTS.items()
    }
    return float(defaults.get(filename, 0.0))


def materialize_route_overrides(
    *,
    stage: str,
    checkpoint: Path,
    lineage_path: Path,
    output_dir: Path,
    route_dir: Path | None = None,
    control_dir: Path | None = None,
    scale_dir: Path | None = None,
    source_override_dir: Path | None = None,
    lineage_slot_path: Path | None = None,
    root_lineage_path: Path | None = None,
    source_route_manifest: Path | None = None,
    base_env: Path | None = None,
    allow_support_defaults: bool = False,
    appended_route_mode: str = "inherit",
) -> dict[str, Any]:
    """Expand every route by explicit topology lineage and record provenance."""

    checkpoint = checkpoint.resolve()
    lineage_path = lineage_path.resolve()
    output_dir = output_dir.resolve()
    route_dir = route_dir.resolve() if route_dir is not None else None
    control_dir = control_dir.resolve() if control_dir is not None else None
    scale_dir = scale_dir.resolve() if scale_dir is not None else None
    source_override_dir = (
        source_override_dir.resolve() if source_override_dir is not None else None
    )
    source_paths = _collect_sources(
        route_dir=route_dir,
        control_dir=control_dir,
        scale_dir=scale_dir,
        source_override_dir=source_override_dir,
    )
    if output_dir in {path.parent.resolve() for path in source_paths.values()}:
        raise RouteMaterializerError(
            f"Refusing to materialize routes into a source directory: {output_dir}"
        )

    expected_count = _checkpoint_gaussian_count(checkpoint)
    lineage = _load_index_vector(lineage_path, "Lineage")
    if lineage.size != expected_count:
        raise RouteMaterializerError(
            f"Lineage cardinality mismatch: {lineage_path} has N={lineage.size}, "
            f"checkpoint has N={expected_count}"
        )
    src_pres = np.load(
        source_paths[ROUTE_OVERRIDE_FILENAMES["src_pres"]],
        mmap_mode="r",
        allow_pickle=False,
    )
    source_count = int(src_pres.shape[0])
    if expected_count < source_count:
        raise RouteMaterializerError(
            f"Checkpoint N={expected_count} is smaller than source route N={source_count}"
        )
    if not np.array_equal(
        lineage[:source_count], np.arange(source_count, dtype=np.int64)
    ):
        raise RouteMaterializerError(
            "Lineage must preserve the source Gaussian prefix by identity"
        )
    if lineage.size and (lineage.min() < -1 or lineage.max() >= source_count):
        raise RouteMaterializerError(
            f"Lineage references must be -1 or [0,{source_count}); "
            f"observed min/max={lineage.min()}/{lineage.max()}"
        )
    support_count = int((lineage < 0).sum())
    if support_count and not allow_support_defaults:
        raise RouteMaterializerError(
            f"{stage} lineage contains {support_count} default-routed children; "
            "only support birth may opt into editable defaults"
        )

    slot = None
    if lineage_slot_path is not None:
        lineage_slot_path = lineage_slot_path.resolve()
        slot = _load_index_vector(lineage_slot_path, "Lineage slot")
        if slot.size != expected_count:
            raise RouteMaterializerError(
                f"Lineage slot cardinality mismatch: {lineage_slot_path} has "
                f"N={slot.size}, checkpoint has N={expected_count}"
            )

    root_lineage = None
    if root_lineage_path is not None:
        root_lineage_path = root_lineage_path.resolve()
        root_lineage = _load_index_vector(root_lineage_path, "Root lineage")
        if root_lineage.size != expected_count:
            raise RouteMaterializerError(
                f"Root lineage cardinality mismatch: {root_lineage_path} has "
                f"N={root_lineage.size}, checkpoint has N={expected_count}"
            )
        if root_lineage.size and root_lineage.min() < -1:
            raise RouteMaterializerError(
                "Root lineage references must be -1 or a source index"
            )

    if appended_route_mode not in {"inherit", "editable-defaults"}:
        raise RouteMaterializerError(
            "appended_route_mode must be 'inherit' or 'editable-defaults', "
            f"got {appended_route_mode!r}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    appended = np.arange(expected_count, dtype=np.int64) >= source_count
    inherited = lineage >= 0
    if appended_route_mode == "editable-defaults":
        inherited = inherited & ~appended

    route_records: dict[str, dict[str, Any]] = {}
    for filename, source_path in sorted(source_paths.items()):
        source = np.load(source_path, allow_pickle=False)
        if source.ndim < 1 or int(source.shape[0]) != source_count:
            raise RouteMaterializerError(
                f"Source route cardinality mismatch: {source_path} has "
                f"shape={source.shape}, expected first dimension {source_count}"
            )
        expanded = np.full(
            (expected_count,) + tuple(source.shape[1:]),
            _support_default(filename),
            dtype=source.dtype,
        )
        expanded[inherited] = source[lineage[inherited]]
        output_path = output_dir / filename
        np.save(output_path, expanded, allow_pickle=False)
        route_records[filename] = {
            "source": str(source_path.resolve()),
            "source_sha256": _sha256_file(source_path),
            "source_shape": [int(value) for value in source.shape],
            "support_default": _support_default(filename),
            "output": str(output_path),
            "output_sha256": _sha256_file(output_path),
            "output_shape": [int(value) for value in expanded.shape],
        }

    copied_lineage = output_dir / "route_parent_indices.npy"
    np.save(copied_lineage, lineage, allow_pickle=False)
    copied_slot = None
    if slot is not None:
        copied_slot = output_dir / "route_lineage_slot.npy"
        np.save(copied_slot, slot, allow_pickle=False)
    copied_root = None
    if root_lineage is not None:
        copied_root = output_dir / "route_root_parent_indices.npy"
        np.save(copied_root, root_lineage, allow_pickle=False)

    manifest: dict[str, Any] = {
        "schema_version": 2,
        "stage": stage,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256_file(checkpoint),
        "checkpoint_gaussians": expected_count,
        "source_gaussians": source_count,
        "lineage": {
            "source": str(lineage_path),
            "source_sha256": _sha256_file(lineage_path),
            "copy": str(copied_lineage),
            "copy_sha256": _sha256_file(copied_lineage),
            "inherited_count": int(inherited.sum()),
            "appended_count": int(appended.sum()),
            "appended_route_mode": appended_route_mode,
            "editable_default_count": int((appended & ~inherited).sum()),
            "support_default_count": support_count,
            "slot_source": str(lineage_slot_path) if lineage_slot_path else "",
            "slot_source_sha256": (
                _sha256_file(lineage_slot_path) if lineage_slot_path else ""
            ),
            "slot_copy": str(copied_slot) if copied_slot else "",
            "slot_copy_sha256": _sha256_file(copied_slot) if copied_slot else "",
            "root_source": str(root_lineage_path) if root_lineage_path else "",
            "root_source_sha256": (
                _sha256_file(root_lineage_path) if root_lineage_path else ""
            ),
            "root_copy": str(copied_root) if copied_root else "",
            "root_copy_sha256": _sha256_file(copied_root) if copied_root else "",
        },
        "support_defaults_opted_in": bool(allow_support_defaults),
        "routes": route_records,
        "source_route_manifest": (
            {
                "path": str(source_route_manifest.resolve()),
                "sha256": _sha256_file(source_route_manifest.resolve()),
            }
            if source_route_manifest is not None
            else None
        ),
        "base_environment": (
            {
                "path": str(base_env.resolve()),
                "sha256": _sha256_file(base_env.resolve()),
            }
            if base_env is not None
            else None
        ),
    }
    manifest_path = output_dir / "route_lineage_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    if base_env is not None:
        env_path = output_dir / "route_outputs.env"
        env_path.write_text(
            f"source {shlex.quote(str(base_env.resolve()))}\n"
            f"export GSEDIT_ROUTE_DIR={shlex.quote(str(output_dir))}\n"
            f"export GSEDIT_ROUTE_OVERRIDE_DIR={shlex.quote(str(output_dir))}\n"
            "export GSEDIT_ROUTE_LINEAGE_MANIFEST="
            f"{shlex.quote(str(manifest_path))}\n",
            encoding="utf-8",
        )
        manifest["route_environment"] = {
            "path": str(env_path),
            "sha256": _sha256_file(env_path),
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    return manifest


def validate_route_overrides(
    *, checkpoint: Path, route_dir: Path, include_hashes: bool = True
) -> dict[str, Any]:
    """Require a complete route set with exactly checkpoint cardinality."""

    checkpoint = checkpoint.resolve()
    route_dir = route_dir.resolve()
    paths = {
        name: route_dir / filename
        for name, filename in ROUTE_OVERRIDE_FILENAMES.items()
    }
    missing = [f"{name}: {path}" for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing route artifacts:\n" + "\n".join(missing)
        )
    count = _checkpoint_gaussian_count(checkpoint)
    shapes: dict[str, list[int]] = {}
    for name, path in paths.items():
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.ndim < 1 or int(array.shape[0]) != count:
            raise RouteMaterializerError(
                f"Route cardinality mismatch for {name}: {path} has "
                f"shape={array.shape}, checkpoint N={count}"
            )
        shapes[name] = [int(value) for value in array.shape]
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_gaussians": count,
        "route_dir": str(route_dir),
        "route_shapes": shapes,
        "route_sha256": (
            {name: _sha256_file(path) for name, path in paths.items()}
            if include_hashes
            else {}
        ),
    }


def _materialize_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "materialize",
        help="Expand routes through explicit topology lineage.",
    )
    parser.add_argument("--stage", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--lineage-slot", type=Path)
    parser.add_argument("--root-lineage", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--route-dir", type=Path)
    parser.add_argument("--control-dir", type=Path)
    parser.add_argument("--scale-dir", type=Path)
    parser.add_argument("--source-override-dir", type=Path)
    parser.add_argument("--source-route-manifest", type=Path)
    parser.add_argument("--base-env", type=Path)
    parser.add_argument("--allow-support-defaults", action="store_true")
    parser.add_argument(
        "--appended-route-mode",
        choices=("inherit", "editable-defaults"),
        default="inherit",
    )


def _validate_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "validate",
        help="Validate complete checkpoint-length route overrides.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--route-dir", type=Path, required=True)
    parser.add_argument("--skip-hash-report", action="store_true")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    _materialize_parser(subparsers)
    _validate_parser(subparsers)
    arguments = parser.parse_args(argv)
    if arguments.operation == "materialize":
        result = materialize_route_overrides(
            stage=arguments.stage,
            checkpoint=arguments.checkpoint,
            lineage_path=arguments.lineage,
            lineage_slot_path=arguments.lineage_slot,
            root_lineage_path=arguments.root_lineage,
            output_dir=arguments.output_dir,
            route_dir=arguments.route_dir,
            control_dir=arguments.control_dir,
            scale_dir=arguments.scale_dir,
            source_override_dir=arguments.source_override_dir,
            source_route_manifest=arguments.source_route_manifest,
            base_env=arguments.base_env,
            allow_support_defaults=arguments.allow_support_defaults,
            appended_route_mode=arguments.appended_route_mode,
        )
    else:
        result = validate_route_overrides(
            checkpoint=arguments.checkpoint,
            route_dir=arguments.route_dir,
            include_hashes=not arguments.skip_hash_report,
        )
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ROUTE_OVERRIDE_FILENAMES",
    "RouteMaterializerError",
    "materialize_route_overrides",
    "validate_route_overrides",
]
