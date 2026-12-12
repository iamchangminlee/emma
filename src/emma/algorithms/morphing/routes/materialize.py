"""Extend editability maps only when subdivision changes the topology."""

from pathlib import Path

import numpy as np
import torch

class RouteMaterializerError(RuntimeError):
    """The Gaussian topology or map cardinality does not match the checkpoint."""


# The first member of a split family keeps the parent's index and weights.
# Appended members use these defaults, including zero hair-to-skin eligibility.
CHILD_DEFAULTS = {
    "src_pres": 0.0,
    "tgt_app": 1.0,
    "hair2skin": 0.0,
    "geo_edit": 1.0,
    "app_edit": 1.0,
    "opacity_edit": 1.0,
    "source_alpha_preserve": 0.0,
    "scale_expand": 0.0,
    "scale_shrink": 0.0,
}


def load_scalar_map(path: Path, count: int, *, mmap_mode: str | None = None) -> np.ndarray:
    """Read one finite score per Gaussian in checkpoint order."""
    if path.resolve() != path.absolute() or not path.is_file():
        raise RouteMaterializerError(f"missing or redirected editability map: {path}")
    values = np.load(path, mmap_mode=mmap_mode, allow_pickle=False)
    if values.shape != (count,) or values.dtype.kind not in "bifu":
        raise RouteMaterializerError(f"{path} must contain {count} scalar scores, got {values.shape} {values.dtype}")
    values = values.astype(np.float32, copy=False)
    if not np.isfinite(values).all():
        raise RouteMaterializerError(f"non-finite editability scores: {path}")
    return values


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


def source_routes(context) -> dict[str, Path]:
    """Use the computed maps in place until the checkpoint gains children."""
    paths = context.paths
    return {
        "src_pres": context.inputs.route_dir / "gaussian_src_pres.npy",
        "tgt_app": context.inputs.route_dir / "gaussian_tgt_app.npy",
        "hair2skin": context.inputs.route_dir / "gaussian_hair2skin.npy",
        "geo_edit": paths.controls_dir / "gaussian_geo_edit.npy",
        "app_edit": paths.controls_dir / "gaussian_app_edit.npy",
        "opacity_edit": paths.controls_dir / "gaussian_opacity_edit.npy",
        "source_alpha_preserve": paths.controls_dir / "gaussian_source_alpha_preserve.npy",
        "scale_expand": paths.scale_dir / "gaussian_scale_expand.npy",
        "scale_shrink": paths.scale_dir / "gaussian_scale_shrink.npy",
    }


def subdivided_routes(directory: Path) -> dict[str, Path]:
    return {name: directory / f"gaussian_{name}.npy" for name in CHILD_DEFAULTS}


def validate_routes(checkpoint: Path, routes: dict[str, Path]) -> int:
    count = checkpoint_count(checkpoint)
    for path in routes.values():
        load_scalar_map(path, count, mmap_mode="r")
    return count


def extend_routes(context, original, expanded) -> None:
    paths = context.paths
    original_count = checkpoint_count(paths.warmup_checkpoint)
    count = checkpoint_count(paths.birth_checkpoint)
    parents = _load_index_vector(paths.birth_parent_lineage, "Gaussian parents")
    slots = _load_index_vector(paths.birth_lineage_slot, "Child slots")
    if (parents.size != count or slots.size != count or count < original_count
            or not np.array_equal(parents[:original_count], np.arange(original_count))
            or np.any(parents < 0) or np.any(parents >= original_count)):
        raise RouteMaterializerError("subdivision lineage does not match the checkpoint")

    # Validate every original row before writing any expanded route.
    sources = {name: load_scalar_map(original[name], original_count) for name in CHILD_DEFAULTS}
    paths.joint_routes.mkdir(parents=True, exist_ok=False)
    for name, source in sources.items():
        values = np.full(count, CHILD_DEFAULTS[name], dtype=source.dtype)
        values[:original_count] = source
        np.save(expanded[name], values, allow_pickle=False)
