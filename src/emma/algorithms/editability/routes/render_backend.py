"""Backend for the detached route-render stage."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
from pathlib import Path
import sys
from types import ModuleType
from typing import Sequence

from emma.paths import EMMS_DEPENDENCY_SOURCE_ROOT
from emma.algorithms.editability.routes import render as native_stage
from emma.algorithms.editability.adapters.multiview import (
    install_canonical_multiview,
)
from emma.algorithms.editability.adapters.multiview_dependencies import (
    install_multiview_dependencies,
)
from emma.algorithms.editability.adapters.model_loader import (
    install_model_loader,
)
from emma.algorithms.editability.adapters.stage import install_exact_stage


class MapRouteRenderBackendError(RuntimeError):
    """Raised when the route-render backend cannot bind exactly."""


REFERENCE_SCRIPT = EMMS_DEPENDENCY_SOURCE_ROOT / (
    "emms-scientific-runtime-v1-adbd99b82822467dc326/ems4d/analysis/"
    "render_route_maps.py"
)
FUNCTION_NAMES = (
    "parse_list",
    "apply_single_motion_npz",
    "route_item_is_front",
    "scalar_colors",
    "blend_route_color",
    "composite_colors",
    "load_maps",
    "qstats",
    "load_gaussian_model",
    "verify_source_timestep_motion",
    "apply_route_color",
    "tensor_to_pil",
    "add_label",
    "save_grid",
    "clean_route_render_dir",
    "main",
)


def _load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_emms_detached_route_render", path
    )
    if spec is None or spec.loader is None:
        raise MapRouteRenderBackendError(
            f"cannot load route-render reference stage: {path}"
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
        raise MapRouteRenderBackendError(
            f"unexpected route-render reference script: {reference_path}"
        )
    detached = _load(reference_path)
    install_multiview_dependencies(detached)
    install_canonical_multiview(detached)
    dependencies = {
        "argparse": detached.argparse,
        "json": detached.json,
        "Path": detached.Path,
        "SimpleNamespace": detached.SimpleNamespace,
        "np": detached.np,
        "torch": detached.torch,
        "nn": detached.nn,
        "Image": detached.Image,
        "ImageDraw": detached.ImageDraw,
        "ImageFont": detached.ImageFont,
        "MAP_SPECS": detached.MAP_SPECS,
        "OUTPUT_ROOT": detached.OUTPUT_ROOT,
        "render": detached.render,
        "apply_external_flame_motion_fields": detached.apply_external_flame_motion_fields,
        "build_ga_scene_multiview_items": detached.build_ga_scene_multiview_items,
        "load_checkpoint": detached.load_checkpoint,
        "replace_flame_shape_static_from_npz": detached.replace_flame_shape_static_from_npz,
        "replace_flame_template_with_obj": detached.replace_flame_template_with_obj,
        "build_dummy_args_for_extract": detached.build_dummy_args_for_extract,
        "Scene": detached.Scene,
        "FlameGaussianModel": detached.FlameGaussianModel,
        "RGB2SH": detached.RGB2SH,
    }
    functions = install_exact_stage(
        native=native_stage,
        detached=detached,
        function_names=FUNCTION_NAMES,
        dependency_objects=dependencies,
        error_type=MapRouteRenderBackendError,
    )
    install_model_loader(detached)
    native_stage.load_gaussian_model = detached.load_gaussian_model
    if (
        inspect.unwrap(functions["main"]).__globals__.get("load_gaussian_model")
        is not detached.load_gaussian_model
    ):
        raise MapRouteRenderBackendError(
            "route-render main model-loader identity mismatch"
        )
    stage_argv = list(arguments.stage_argv)
    if stage_argv and stage_argv[0] == "--":
        stage_argv.pop(0)
    previous_argv = sys.argv
    try:
        sys.argv = [str(reference_path), *stage_argv]
        print("[EMMS-NATIVE-MAP-OVERRIDE] route-render stage", flush=True)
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
            "[EMMS-NATIVE-MAP-OVERRIDE] route-render model loader",
            flush=True,
        )
        functions["main"]()
    finally:
        sys.argv = previous_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["MapRouteRenderBackendError", "main"]
