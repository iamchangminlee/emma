"""Backend that installs EMMS source-hair functions into the staged runtime."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
from pathlib import Path
import sys
from types import ModuleType
from typing import Sequence

from emma.paths import EMMS_DEPENDENCY_SOURCE_ROOT
from emma.algorithms.editability.source import hair_masks as native_masks
from emma.algorithms.editability.source import hair as native_stage
from emma.algorithms.editability.adapters.argument_schemas import (
    install_argument_schemas,
)
from emma.algorithms.editability.adapters.checkpoint_loader import (
    install_checkpoint_loader,
)
from emma.algorithms.editability.adapters.gaussian_renderer import (
    install_gaussian_render,
)
from emma.algorithms.editability.source.hair_render import (
    install_source_hair_render_primitives,
)
from emma.algorithms.editability.adapters.target_helpers import (
    install_target_helpers,
)


class MapSourceHairBackendError(RuntimeError):
    """Raised when the source-hair backend cannot bind exactly."""


REFERENCE_SCRIPT = EMMS_DEPENDENCY_SOURCE_ROOT / (
    "emms-scientific-runtime-v1-adbd99b82822467dc326/ems4d/analysis/"
    "build_source_hair_multiview.py"
)
MASK_FUNCTION_NAMES = (
    "source_label_rgb_hair",
    "source_hair_candidate",
)
STAGE_FUNCTION_NAMES = (
    "parse_range",
    "build_args",
    "parse_cam_id",
    "parse_timestep",
    "pick_cam",
    "load_binding",
    "load_parser",
    "parse_hair",
    "alpha_iou",
    "overlay",
    "add_label",
    "save_contact",
    "main",
)


def _load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_emms_detached_source_hair",
        path,
    )
    if spec is None or spec.loader is None:
        raise MapSourceHairBackendError(f"cannot load reference stage: {path}")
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
        raise MapSourceHairBackendError(
            f"unexpected source-hair reference script: {reference_path}"
        )
    detached = _load(reference_path)
    install_argument_schemas(detached)
    install_checkpoint_loader(detached)
    install_source_hair_render_primitives(detached)
    install_gaussian_render(detached)
    install_target_helpers(detached)
    native_masks.np = detached.np
    native_masks.Path = detached.Path
    for name in MASK_FUNCTION_NAMES:
        function = getattr(native_masks, name)
        if (
            function.__globals__.get("np") is not detached.np
            or function.__globals__.get("Path") is not detached.Path
        ):
            raise MapSourceHairBackendError(
                f"native source-hair dependency mismatch: {name}"
            )
        setattr(detached, name, function)
        if getattr(detached, name) is not function:
            raise MapSourceHairBackendError(
                f"native source-hair function mismatch: {name}"
            )
    dependency_objects = {
        "argparse": detached.argparse,
        "json": detached.json,
        "ArgumentParser": detached.ArgumentParser,
        "Path": detached.Path,
        "np": detached.np,
        "torch": detached.torch,
        "F": detached.F,
        "Image": detached.Image,
        "ImageDraw": detached.ImageDraw,
        "ModelParams": detached.ModelParams,
        "OptimizationParams": detached.OptimizationParams,
        "PipelineParams": detached.PipelineParams,
        "FlameGaussianModel": detached.FlameGaussianModel,
        "Scene": detached.Scene,
        "load_checkpoint": detached.load_checkpoint,
        "NVDiffRenderer": detached.NVDiffRenderer,
        "render": detached.render,
        "project_gaussian_centers_to_pixels": (
            detached.project_gaussian_centers_to_pixels
        ),
        "render_current_bound_mesh_alpha": (
            detached.render_current_bound_mesh_alpha
        ),
        "fit_max_side": detached.fit_max_side,
        "largest_connected_component": detached.largest_connected_component,
        "rasterize_face_ids": detached.rasterize_face_ids,
        "resolve_parser_model": detached.resolve_parser_model,
        "source_label_rgb_hair": detached.source_label_rgb_hair,
        "source_hair_candidate": detached.source_hair_candidate,
    }
    for name, value in dependency_objects.items():
        setattr(native_stage, name, value)
    stage_functions = {
        name: getattr(native_stage, name) for name in STAGE_FUNCTION_NAMES
    }
    for name, function in stage_functions.items():
        setattr(native_stage, name, function)

    observed_dependencies: set[str] = set()
    for function_name, function in stage_functions.items():
        function_globals = inspect.unwrap(function).__globals__
        referenced_names = set(inspect.unwrap(function).__code__.co_names)
        for name, expected in dependency_objects.items():
            if name not in referenced_names:
                continue
            observed_dependencies.add(name)
            if function_globals.get(name) is not expected:
                raise MapSourceHairBackendError(
                    "native source-hair stage dependency mismatch: "
                    f"{function_name}:{name}"
                )
        for name, expected in stage_functions.items():
            if name in referenced_names and function_globals.get(name) is not expected:
                raise MapSourceHairBackendError(
                    "native source-hair stage call mismatch: "
                    f"{function_name}:{name}"
                )
        setattr(detached, function_name, function)
        if getattr(detached, function_name) is not function:
            raise MapSourceHairBackendError(
                f"native source-hair stage function mismatch: {function_name}"
            )
    missing_dependencies = set(dependency_objects) - observed_dependencies
    if missing_dependencies:
        raise MapSourceHairBackendError(
            "unobserved source-hair stage dependencies: "
            f"{sorted(missing_dependencies)}"
        )
    stage_argv = list(arguments.stage_argv)
    if stage_argv and stage_argv[0] == "--":
        stage_argv.pop(0)
    previous_argv = sys.argv
    try:
        sys.argv = [str(reference_path), *stage_argv]
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] source-hair label and candidate masks",
            flush=True,
        )
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] source-hair argument schemas",
            flush=True,
        )
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] source-hair multiview stage",
            flush=True,
        )
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] source-hair target helpers",
            flush=True,
        )
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] source-hair checkpoint loader",
            flush=True,
        )
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] source-hair render primitives",
            flush=True,
        )
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] source-hair Gaussian renderer",
            flush=True,
        )
        detached.main()
    finally:
        sys.argv = previous_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["MapSourceHairBackendError", "main"]
