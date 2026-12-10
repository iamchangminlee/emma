"""Backend for the detached target-hair overlap stage."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
from pathlib import Path
import sys
from types import ModuleType
from typing import Sequence

from emma.paths import EMMS_DEPENDENCY_SOURCE_ROOT
from emma.algorithms.editability.target import hair as native_stage
from emma.algorithms.editability.adapters.multiview import (
    install_canonical_multiview,
)
from emma.algorithms.editability.adapters.multiview_dependencies import (
    install_multiview_dependencies,
)
from emma.algorithms.editability.adapters.model_loader import (
    install_model_loader,
)


class MapTargetHairBackendError(RuntimeError):
    """Raised when the target-hair backend cannot bind exactly."""


REFERENCE_SCRIPT = EMMS_DEPENDENCY_SOURCE_ROOT / (
    "emms-scientific-runtime-v1-adbd99b82822467dc326/ems4d/analysis/"
    "build_front_hair_overlap.py"
)
STAGE_FUNCTION_NAMES = (
    "load_binding",
    "parse_range",
    "apply_single_motion_npz",
    "cam_id_from_name",
    "make_contact_sheet",
    "detect_front_hair",
    "fit_max_side",
    "largest_connected_component",
    "resolve_parser_model",
    "load_hair_parser",
    "detect_hair_parser_loaded",
    "detect_front_hair_parser",
    "project_vertices",
    "rasterize_face_ids",
    "iou_with_alpha",
    "color_overlay",
    "colorize_parser_label",
    "main",
)


def _load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_emms_detached_target_hair", path
    )
    if spec is None or spec.loader is None:
        raise MapTargetHairBackendError(
            f"cannot load target-hair reference stage: {path}"
        )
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
        raise MapTargetHairBackendError(
            f"unexpected target-hair reference script: {reference_path}"
        )
    detached = _load(reference_path)
    install_model_loader(detached)
    install_multiview_dependencies(detached)
    install_canonical_multiview(detached)
    dependency_objects = {
        "argparse": detached.argparse,
        "json": detached.json,
        "SimpleNamespace": detached.SimpleNamespace,
        "Path": detached.Path,
        "np": detached.np,
        "torch": detached.torch,
        "F": detached.F,
        "Image": detached.Image,
        "ImageDraw": detached.ImageDraw,
        "EMS4D_ROOT": detached.EMS4D_ROOT,
        "load_gaussian_model": detached.load_gaussian_model,
        "build_ga_scene_multiview_items": (
            detached.build_ga_scene_multiview_items
        ),
    }
    for name, value in dependency_objects.items():
        setattr(native_stage, name, value)
    stage_functions = {
        name: getattr(native_stage, name) for name in STAGE_FUNCTION_NAMES
    }
    observed_dependencies: set[str] = set()
    for function_name, function in stage_functions.items():
        unwrapped = inspect.unwrap(function)
        function_globals = unwrapped.__globals__
        referenced_names = set(unwrapped.__code__.co_names)
        for name, expected in dependency_objects.items():
            if name not in referenced_names:
                continue
            observed_dependencies.add(name)
            if function_globals.get(name) is not expected:
                raise MapTargetHairBackendError(
                    "native target-hair dependency mismatch: "
                    f"{function_name}:{name}"
                )
        for name, expected in stage_functions.items():
            if name in referenced_names and function_globals.get(name) is not expected:
                raise MapTargetHairBackendError(
                    "native target-hair call mismatch: "
                    f"{function_name}:{name}"
                )
        setattr(detached, function_name, function)
        if getattr(detached, function_name) is not function:
            raise MapTargetHairBackendError(
                f"native target-hair function mismatch: {function_name}"
            )
    missing_dependencies = set(dependency_objects) - observed_dependencies
    if missing_dependencies:
        raise MapTargetHairBackendError(
            "unobserved target-hair dependencies: "
            f"{sorted(missing_dependencies)}"
        )
    stage_argv = list(arguments.stage_argv)
    if stage_argv and stage_argv[0] == "--":
        stage_argv.pop(0)
    previous_argv = sys.argv
    try:
        sys.argv = [str(reference_path), *stage_argv]
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] target-hair overlap stage",
            flush=True,
        )
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] canonical multiview assembly",
            flush=True,
        )
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] canonical multiview "
            "dependencies",
            flush=True,
        )
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] target-hair model loader",
            flush=True,
        )
        detached.main()
    finally:
        sys.argv = previous_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["MapTargetHairBackendError", "main"]
