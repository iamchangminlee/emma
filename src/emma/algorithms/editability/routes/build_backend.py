"""Backend for the detached base-route stage."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from typing import Sequence

from emma.paths import EMMS_DEPENDENCY_SOURCE_ROOT
from emma.algorithms.editability.routes import build as native_stage
from emma.algorithms.editability.adapters.stage import install_exact_stage


class MapBaseRouteBackendError(RuntimeError):
    """Raised when the base-route backend cannot bind exactly."""


REFERENCE_SCRIPT = EMMS_DEPENDENCY_SOURCE_ROOT / (
    "emms-scientific-runtime-v1-adbd99b82822467dc326/ems4d/tools/"
    "build_base_routes.py"
)
FUNCTION_NAMES = (
    "parse_obj",
    "robust01",
    "load_mask_dict",
    "face_labels",
    "stats",
    "load_binding",
    "load_human_ga_mesh_zero",
    "load_material",
    "main",
)


def _load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("_emms_detached_base_route", path)
    if spec is None or spec.loader is None:
        raise MapBaseRouteBackendError(
            f"cannot load base-route reference stage: {path}"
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
        raise MapBaseRouteBackendError(
            f"unexpected base-route reference script: {reference_path}"
        )
    detached = _load(reference_path)
    dependencies = {
        "argparse": detached.argparse,
        "json": detached.json,
        "pickle": detached.pickle,
        "shutil": detached.shutil,
        "ArgumentParser": detached.ArgumentParser,
        "Counter": detached.Counter,
        "Path": detached.Path,
        "np": detached.np,
        "torch": detached.torch,
        "MASKS": detached.MASKS,
        "DEFAULT_CKPT": detached.DEFAULT_CKPT,
        "SOURCE_PATH": detached.SOURCE_PATH,
        "EDIT_FACE_LABELS": detached.EDIT_FACE_LABELS,
        "SKIN_MATERIAL_IDS": detached.SKIN_MATERIAL_IDS,
        "HAIR_MATERIAL_ID": detached.HAIR_MATERIAL_ID,
        "EYE_OR_BROW_MATERIAL_ID": detached.EYE_OR_BROW_MATERIAL_ID,
        "TEETH_MATERIAL_ID": detached.TEETH_MATERIAL_ID,
        "INNER_LIP_FINE_ID": detached.INNER_LIP_FINE_ID,
        "SOURCE_HAIR_RGB_WEIGHT": detached.SOURCE_HAIR_RGB_WEIGHT,
        "INNER_LIP_RGB_WEIGHT": detached.INNER_LIP_RGB_WEIGHT,
        "TEETH_RGB_WEIGHT": detached.TEETH_RGB_WEIGHT,
        "SOURCE_ALPHA_WEIGHT": detached.SOURCE_ALPHA_WEIGHT,
        "LABEL_SPECS": detached.LABEL_SPECS,
        "OUTPUT_ROOT": detached.OUTPUT_ROOT,
        "ModelParams": detached.ModelParams,
        "OptimizationParams": detached.OptimizationParams,
        "PipelineParams": detached.PipelineParams,
        "FlameGaussianModel": detached.FlameGaussianModel,
        "Scene": detached.Scene,
        "load_checkpoint": detached.load_checkpoint,
        "load_human_ga_mesh": detached.load_human_ga_mesh,
    }
    functions = install_exact_stage(
        native=native_stage,
        detached=detached,
        function_names=FUNCTION_NAMES,
        dependency_objects=dependencies,
        error_type=MapBaseRouteBackendError,
    )
    stage_argv = list(arguments.stage_argv)
    if stage_argv and stage_argv[0] == "--":
        stage_argv.pop(0)
    previous_argv = sys.argv
    try:
        sys.argv = [str(reference_path), *stage_argv]
        print("[EMMS-NATIVE-MAP-OVERRIDE] base-route stage", flush=True)
        functions["main"]()
    finally:
        sys.argv = previous_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["MapBaseRouteBackendError", "main"]
