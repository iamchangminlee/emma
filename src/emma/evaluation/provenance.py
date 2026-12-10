"""Compact provenance records for the active evaluation implementation.

The scientific runtime already authenticates external dependencies when they
are imported.  Evaluation manifests therefore only need to identify the EMMS
implementation files and the pinned external source hashes they use.  This
keeps result manifests useful for reproducibility without embedding the old
historical verifier graph in every run.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable


class EvaluationProvenanceError(RuntimeError):
    """Raised when an active evaluation source file cannot be authenticated."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=None)
def _source(path_text: str, symbols: tuple[str, ...]) -> dict[str, Any]:
    path = Path(path_text).resolve(strict=True)
    if not path.is_file() or path.is_symlink() or path.stat().st_size == 0:
        raise EvaluationProvenanceError(f"unsafe evaluation source: {path}")
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "symbols": list(symbols),
    }


def module_source(module: ModuleType, *symbols: str) -> dict[str, Any]:
    """Describe one active Python module and the symbols used from it."""

    origin = getattr(module, "__file__", None)
    if not origin:
        raise EvaluationProvenanceError(f"module has no source origin: {module!r}")
    missing = [name for name in symbols if not hasattr(module, name)]
    if missing:
        raise EvaluationProvenanceError(
            f"evaluation module {module.__name__} omits symbols: {missing}"
        )
    return _source(str(origin), tuple(symbols))


def _sources(records: Iterable[tuple[ModuleType, tuple[str, ...]]]) -> list[dict[str, Any]]:
    return [module_source(module, *symbols) for module, symbols in records]


def checkpoint_loader_provenance() -> dict[str, Any]:
    from emma.algorithms import routecore_checkpoint as checkpoint_loader

    return module_source(
        checkpoint_loader,
        "ensure_gaussian_trainable_tensors",
        "load_checkpoint",
    )


def flame_identity_provenance() -> dict[str, Any]:
    from emma.evaluation import flame_identity

    return module_source(flame_identity, "replace_flame_shape_static_from_npz")


def flame_motion_provenance() -> dict[str, Any]:
    from emma.evaluation import flame_motion

    return module_source(flame_motion, "apply_external_flame_motion_fields")


def gaussian_rgb_renderer_provenance() -> dict[str, Any]:
    from emma.evaluation import gaussian_rgb_render

    return {
        "implementation": module_source(gaussian_rgb_render, "render"),
        "external_module": "gaussian_renderer",
        "external_source_sha256": gaussian_rgb_render.GAUSSIAN_RENDERER_SHA256,
    }


def minicam_provenance() -> dict[str, Any]:
    from emma.evaluation import minicam

    return {
        "implementation": module_source(minicam, "MiniCam"),
        "external_module": "scene.cameras",
        "external_source_sha256": minicam.CAMERAS_SHA256,
    }


def camera_geometry_provenance() -> dict[str, Any]:
    from emma.evaluation import camera_geometry

    return {
        "implementation": module_source(
            camera_geometry,
            "build_minicam_from_c2w",
            "build_minicam_from_transforms_frame",
            "pick_reference_scene_camera",
        ),
        "external_module": "utils.graphics_utils",
        "external_source_sha256": camera_geometry.GRAPHICS_UTILS_SHA256,
    }


def model_loader_provenance() -> dict[str, Any]:
    from emma.algorithms import routecore_checkpoint as checkpoint_loader
    from emma.evaluation import (
        dataset_args_v2,
        flame_identity,
        flame_motion,
        flame_template,
        model_loader_v4,
    )

    return {
        "implementation": module_source(model_loader_v4, "load_gaussian_model"),
        "dependencies": _sources(
            (
                (dataset_args_v2, ("build_dummy_args_for_extract",)),
                (checkpoint_loader, ("load_checkpoint",)),
                (flame_identity, ("replace_flame_shape_static_from_npz",)),
                (flame_motion, ("apply_external_flame_motion_fields",)),
                (flame_template, ("replace_flame_template_with_obj",)),
            )
        ),
    }


def gcd_metric_provenance() -> dict[str, Any]:
    from emma.evaluation import gcd_metric

    return module_source(
        gcd_metric,
        "compute_gcd",
        "weighted_min_dist",
        "weighted_min_dist_kdtree",
    )


def coverage_primitives_provenance() -> dict[str, Any]:
    from emma.algorithms import (
        canonical_mvc_alpha_render,
        canonical_mvc_textured_mesh_loader,
    )

    return {
        "sources": _sources(
            (
                (
                    canonical_mvc_alpha_render,
                    ("render_gaussian_alpha_map",),
                ),
                (
                    canonical_mvc_textured_mesh_loader,
                    ("CanonicalMVCTexturedMesh", "canonical_mvc_load_textured_obj"),
                ),
            )
        )
    }


def textured_mesh_renderer_provenance() -> dict[str, Any]:
    from emma.evaluation import textured_mesh_renderer

    return {
        "implementation": module_source(
            textured_mesh_renderer,
            "Renderer",
            "preload_cached_nvdiffrast_plugin",
            "safe_normalize",
            "scale_img_nhwc",
        ),
        "external_module": "local_renderer",
        "external_source_sha256": textured_mesh_renderer.LOCAL_RENDERER_SHA256,
    }


__all__ = [
    "EvaluationProvenanceError",
    "camera_geometry_provenance",
    "checkpoint_loader_provenance",
    "coverage_primitives_provenance",
    "flame_identity_provenance",
    "flame_motion_provenance",
    "gaussian_rgb_renderer_provenance",
    "gcd_metric_provenance",
    "minicam_provenance",
    "model_loader_provenance",
    "module_source",
    "textured_mesh_renderer_provenance",
]
