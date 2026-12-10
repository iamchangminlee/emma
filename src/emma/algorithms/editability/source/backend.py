"""Backend for the detached source-avatar map stage."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
from pathlib import Path
import sys
from types import ModuleType
from typing import Sequence

import numpy as np

from emma.paths import EMMS_DEPENDENCY_SOURCE_ROOT
from emma.algorithms.editability.source import avatar_geometry as native
from emma.algorithms.editability.source import checkpoint as native_checkpoint
from emma.algorithms.editability.source import flame_semantics as native_semantics
from emma.algorithms.editability.source import distribution_prior as native_distribution
from emma.algorithms.editability.source import material_labels as native_material
from emma.algorithms.editability.source import material_diagnostics as native_diagnostics
from emma.algorithms.editability.source import material_remap as native_remap
from emma.algorithms.editability.source import assets as native_main
class MapSourceAvatarBackendError(RuntimeError):
    """Raised when the source-avatar backend cannot bind exactly."""


REFERENCE_SCRIPT = EMMS_DEPENDENCY_SOURCE_ROOT / (
    "emms-scientific-runtime-v1-adbd99b82822467dc326/ems4d/tools/"
    "build_source_avatar_assets.py"
)
FUNCTION_NAMES = (
    "per_face_deviation",
    "per_face_residual",
    "classify_material",
)
CONSTANT_NAMES = (
    "SKIN_FACE",
    "SKIN_NECK",
    "SKIN_EAR",
    "HAIR_LIKE",
    "EYE_PRESERVE",
    "MOUTH_PRESERVE",
    "TEETH_PRESERVE",
    "CLOTH_LIKE",
    "UNKNOWN",
)


def _load_reference(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_emms_detached_source_avatar_assets", path
    )
    if spec is None or spec.loader is None:
        raise MapSourceAvatarBackendError(f"cannot load reference stage: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--reference-script", type=Path, required=True)
    parser.add_argument("stage_argv", nargs=argparse.REMAINDER)
    arguments = parser.parse_args(argv)
    reference_path = arguments.reference_script.resolve()
    if reference_path != REFERENCE_SCRIPT.resolve():
        raise MapSourceAvatarBackendError(
            f"unexpected source-avatar reference script: {reference_path}"
        )
    detached = _load_reference(reference_path)
    for name in CONSTANT_NAMES:
        if getattr(detached, name) != getattr(native, name):
            raise MapSourceAvatarBackendError(
                f"native source-avatar constant mismatch: {name}"
            )
    for name in FUNCTION_NAMES:
        function = getattr(native, name)
        if function.__globals__.get("np") is not np:
            raise MapSourceAvatarBackendError(
                f"native source-avatar dependency mismatch: {name}:np"
            )
        setattr(detached, name, function)
        if getattr(detached, name) is not function:
            raise MapSourceAvatarBackendError(
                f"native source-avatar function object mismatch: {name}"
            )
    native_checkpoint.np = detached.np
    native_checkpoint.torch = detached.torch
    native_checkpoint.SH2RGB = detached.SH2RGB
    checkpoint_function = native_checkpoint.load_checkpoint_arrays
    for name, expected in (
        ("np", detached.np),
        ("torch", detached.torch),
        ("SH2RGB", detached.SH2RGB),
    ):
        if checkpoint_function.__globals__.get(name) is not expected:
            raise MapSourceAvatarBackendError(
                f"native source checkpoint dependency mismatch: {name}"
            )
    detached.load_checkpoint_arrays = checkpoint_function
    if detached.load_checkpoint_arrays is not checkpoint_function:
        raise MapSourceAvatarBackendError(
            "native source checkpoint function object mismatch"
        )
    native_semantics.np = detached.np
    native_semantics.torch = detached.torch
    native_semantics.FlameGaussianModel = detached.FlameGaussianModel
    native_semantics.FINE_NAMES = detached.FINE_NAMES
    semantics_function = native_semantics.canonical_fine_face_labels
    semantics_globals = inspect.unwrap(semantics_function).__globals__
    for name, expected in (
        ("np", detached.np),
        ("torch", detached.torch),
        ("FlameGaussianModel", detached.FlameGaussianModel),
        ("FINE_NAMES", detached.FINE_NAMES),
    ):
        if semantics_globals.get(name) is not expected:
            raise MapSourceAvatarBackendError(
                f"native FLAME semantics dependency mismatch: {name}"
            )
    detached.canonical_fine_face_labels = semantics_function
    if detached.canonical_fine_face_labels is not semantics_function:
        raise MapSourceAvatarBackendError(
            "native FLAME semantics function object mismatch"
        )
    native_distribution.json = detached.json
    native_distribution.np = detached.np
    native_distribution.Path = detached.Path
    native_distribution.load_checkpoint_arrays = detached.load_checkpoint_arrays
    native_distribution.per_face_residual = detached.per_face_residual
    native_distribution.per_face_deviation = detached.per_face_deviation
    distribution_function = native_distribution.build_distribution_prior
    for name, expected in (
        ("json", detached.json),
        ("np", detached.np),
        ("Path", detached.Path),
        ("load_checkpoint_arrays", detached.load_checkpoint_arrays),
        ("per_face_residual", detached.per_face_residual),
        ("per_face_deviation", detached.per_face_deviation),
    ):
        if distribution_function.__globals__.get(name) is not expected:
            raise MapSourceAvatarBackendError(
                f"native distribution-prior dependency mismatch: {name}"
            )
    detached.build_distribution_prior = distribution_function
    if detached.build_distribution_prior is not distribution_function:
        raise MapSourceAvatarBackendError(
            "native distribution-prior function object mismatch"
        )
    native_diagnostics.np = detached.np
    native_diagnostics.Image = detached.Image
    native_diagnostics.ImageDraw = detached.ImageDraw
    native_diagnostics.Path = detached.Path
    for function_name in ("save_label_sheet", "save_legend"):
        function = getattr(native_diagnostics, function_name)
        for name, expected in (
            ("np", detached.np),
            ("Image", detached.Image),
            ("ImageDraw", detached.ImageDraw),
            ("Path", detached.Path),
        ):
            if function.__globals__.get(name) is not expected:
                raise MapSourceAvatarBackendError(
                    f"native material diagnostic dependency mismatch: "
                    f"{function_name}:{name}"
                )
        setattr(detached, function_name, function)
        if getattr(detached, function_name) is not function:
            raise MapSourceAvatarBackendError(
                f"native material diagnostic function mismatch: {function_name}"
            )
    native_material.json = detached.json
    native_material.np = detached.np
    native_material.Path = detached.Path
    native_material.FINE_NAMES = detached.FINE_NAMES
    native_material.MATERIAL_LABEL_MODE = detached.MATERIAL_LABEL_MODE
    native_material.MATERIAL_NAMES = detached.MATERIAL_NAMES
    native_material.load_checkpoint_arrays = detached.load_checkpoint_arrays
    native_material.load_human_ga_mesh_zero = detached.load_human_ga_mesh_zero
    native_material.canonical_fine_face_labels = (
        detached.canonical_fine_face_labels
    )
    native_material.classify_material = detached.classify_material
    native_material.save_label_sheet = detached.save_label_sheet
    native_material.save_legend = detached.save_legend
    material_function = native_material.build_material_labels
    for name, expected in (
        ("json", detached.json),
        ("np", detached.np),
        ("Path", detached.Path),
        ("FINE_NAMES", detached.FINE_NAMES),
        ("MATERIAL_LABEL_MODE", detached.MATERIAL_LABEL_MODE),
        ("MATERIAL_NAMES", detached.MATERIAL_NAMES),
        ("load_checkpoint_arrays", detached.load_checkpoint_arrays),
        ("load_human_ga_mesh_zero", detached.load_human_ga_mesh_zero),
        ("canonical_fine_face_labels", detached.canonical_fine_face_labels),
        ("classify_material", detached.classify_material),
        ("save_label_sheet", detached.save_label_sheet),
        ("save_legend", detached.save_legend),
    ):
        if material_function.__globals__.get(name) is not expected:
            raise MapSourceAvatarBackendError(
                f"native material-label dependency mismatch: {name}"
            )
    detached.build_material_labels = material_function
    if detached.build_material_labels is not material_function:
        raise MapSourceAvatarBackendError(
            "native material-label function object mismatch"
        )
    native_remap.json = detached.json
    native_remap.np = detached.np
    native_remap.Path = detached.Path
    native_remap.FINE_NAMES = detached.FINE_NAMES
    native_remap.MATERIAL_LABEL_MODE = detached.MATERIAL_LABEL_MODE
    native_remap.MATERIAL_NAMES = detached.MATERIAL_NAMES
    native_remap.load_checkpoint_arrays = detached.load_checkpoint_arrays
    native_remap.save_label_sheet = detached.save_label_sheet
    native_remap.save_legend = detached.save_legend
    remap_function = native_remap.remap_material_labels_from_prune
    for name, expected in (
        ("json", detached.json),
        ("np", detached.np),
        ("Path", detached.Path),
        ("FINE_NAMES", detached.FINE_NAMES),
        ("MATERIAL_LABEL_MODE", detached.MATERIAL_LABEL_MODE),
        ("MATERIAL_NAMES", detached.MATERIAL_NAMES),
        ("load_checkpoint_arrays", detached.load_checkpoint_arrays),
        ("save_label_sheet", detached.save_label_sheet),
        ("save_legend", detached.save_legend),
    ):
        if remap_function.__globals__.get(name) is not expected:
            raise MapSourceAvatarBackendError(
                f"native material remap dependency mismatch: {name}"
            )
    detached.remap_material_labels_from_prune = remap_function
    if detached.remap_material_labels_from_prune is not remap_function:
        raise MapSourceAvatarBackendError("native material remap function mismatch")
    native_main.argparse = detached.argparse
    native_main.json = detached.json
    native_main.Path = detached.Path
    native_main.MATERIAL_LABEL_MODE = detached.MATERIAL_LABEL_MODE
    native_main.build_material_labels = detached.build_material_labels
    native_main.remap_material_labels_from_prune = (
        detached.remap_material_labels_from_prune
    )
    native_main.build_distribution_prior = detached.build_distribution_prior
    main_function = native_main.main
    for name, expected in (
        ("argparse", detached.argparse),
        ("json", detached.json),
        ("Path", detached.Path),
        ("MATERIAL_LABEL_MODE", detached.MATERIAL_LABEL_MODE),
        ("build_material_labels", detached.build_material_labels),
        (
            "remap_material_labels_from_prune",
            detached.remap_material_labels_from_prune,
        ),
        ("build_distribution_prior", detached.build_distribution_prior),
    ):
        if main_function.__globals__.get(name) is not expected:
            raise MapSourceAvatarBackendError(
                f"native source asset orchestration dependency mismatch: {name}"
            )
    detached.main = main_function
    if detached.main is not main_function:
        raise MapSourceAvatarBackendError(
            "native source asset orchestration function mismatch"
        )
    stage_argv = list(arguments.stage_argv)
    if stage_argv and stage_argv[0] == "--":
        stage_argv.pop(0)
    previous_argv = sys.argv
    try:
        sys.argv = [str(reference_path), *stage_argv]
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] source-avatar per-face/material primitives",
            flush=True,
        )
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] source-avatar checkpoint decoder",
            flush=True,
        )
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] source-avatar FLAME semantic taxonomy",
            flush=True,
        )
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] source-avatar distribution-prior publisher",
            flush=True,
        )
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] source-avatar material-label publisher",
            flush=True,
        )
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] source-avatar material diagnostic publishers",
            flush=True,
        )
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] source-avatar material prune remapper",
            flush=True,
        )
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] source-avatar asset orchestration",
            flush=True,
        )
        detached.main()
    finally:
        sys.argv = previous_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["MapSourceAvatarBackendError", "main"]
