"""Materialize complete checkpoint-length optimizer routes through lineage."""

from __future__ import annotations

from pathlib import Path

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


def checkpoint_count(path: Path) -> int:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except (TypeError, RuntimeError):
        # Older Torch checkpoints use a non-zip container.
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


def materialize_routes(context, *, subdivided: bool) -> None:
    """Keep the original Gaussian prefix. Appended children use editable defaults."""
    paths = context.paths
    source = _base_route_paths(context.inputs.route_dir, paths.controls_dir, paths.scale_dir)
    if subdivided:
        source = {key: paths.warmup_routes / name for key, name in ROUTE_OVERRIDE_FILENAMES.items()}
        checkpoint, output = paths.birth_checkpoint, paths.joint_routes
    else:
        checkpoint, output = paths.preblend_checkpoint, paths.warmup_routes
    count = checkpoint_count(checkpoint)
    original_count = checkpoint_count(context.inputs.checkpoint)
    if subdivided:
        parents = _load_index_vector(paths.birth_parent_lineage, "Gaussian parents")
        slots = _load_index_vector(paths.birth_lineage_slot, "Child slots")
        if (parents.size != count or slots.size != count or count < original_count
                or not np.array_equal(parents[:original_count], np.arange(original_count))
                or np.any(parents < 0) or np.any(parents >= original_count)):
            raise RouteMaterializerError("subdivision lineage does not match the checkpoint")
    elif count != original_count:
        raise RouteMaterializerError("preblend changed the number of Gaussians")

    output.mkdir(parents=True, exist_ok=False)
    for name, filename in ROUTE_OVERRIDE_FILENAMES.items():
        path = source[name]
        if not path.is_file() or path.is_symlink():
            raise RouteMaterializerError(f"missing or unsafe editability map: {path}")
        values = np.load(path, allow_pickle=False)
        if values.ndim < 1 or len(values) != original_count:
            raise RouteMaterializerError(f"map length does not match the original avatar: {path}")
        if count > original_count:
            expanded = np.full((count, *values.shape[1:]), SUPPORT_ROUTE_DEFAULTS[name], dtype=values.dtype)
            expanded[:original_count] = values
            values = expanded
        np.save(output / filename, values, allow_pickle=False)
    validate_route_overrides(checkpoint=checkpoint, route_dir=output)


def validate_route_overrides(
    *, checkpoint: Path, route_dir: Path
) -> None:
    """Require a complete route set with exactly checkpoint cardinality."""

    checkpoint = checkpoint.resolve()
    route_dir = route_dir.resolve()
    paths = {
        name: route_dir / filename
        for name, filename in ROUTE_OVERRIDE_FILENAMES.items()
    }
    missing = [f"{name}: {path}" for name, path in paths.items() if not path.is_file() or path.is_symlink()]
    if missing:
        raise FileNotFoundError(
            "Missing route artifacts:\n" + "\n".join(missing)
        )
    count = checkpoint_count(checkpoint)
    for name, path in paths.items():
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.ndim < 1 or int(array.shape[0]) != count:
            raise RouteMaterializerError(
                f"Route cardinality mismatch for {name}: {path} has "
                f"shape={array.shape}, checkpoint N={count}"
            )
