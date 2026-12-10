"""Backend for the detached target-distribution stage."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from typing import Sequence

from emma.paths import EMMS_DEPENDENCY_SOURCE_ROOT
from emma.algorithms.editability.target import distribution as native_stage
from emma.algorithms.editability.adapters.stage import install_exact_stage


class MapTargetDistributionBackendError(RuntimeError):
    """Raised when the target-distribution backend cannot bind exactly."""


REFERENCE_SCRIPT = EMMS_DEPENDENCY_SOURCE_ROOT / (
    "emms-scientific-runtime-v1-adbd99b82822467dc326/ems4d/analysis/"
    "build_target_distribution.py"
)
FUNCTION_NAMES = (
    "sh2rgb",
    "load_features_dc",
    "load_map",
    "load_rgb_map",
    "read_rgb",
    "read_mask",
    "fg_bbox",
    "editable_pixel_mask",
    "robust_stats",
    "collect_mesh_tone",
    "weighted_stats",
    "save_tone_panel",
    "main",
)


def _load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_emms_detached_target_distribution", path
    )
    if spec is None or spec.loader is None:
        raise MapTargetDistributionBackendError(
            f"cannot load target-distribution reference stage: {path}"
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
        raise MapTargetDistributionBackendError(
            f"unexpected target-distribution reference script: {reference_path}"
        )
    detached = _load(reference_path)
    dependencies = {
        "argparse": detached.argparse,
        "json": detached.json,
        "shutil": detached.shutil,
        "Path": detached.Path,
        "np": detached.np,
        "torch": detached.torch,
        "Image": detached.Image,
        "ImageDraw": detached.ImageDraw,
        "SH_C0": detached.SH_C0,
        "DEFAULT_HUMAN_CKPT": detached.DEFAULT_HUMAN_CKPT,
    }
    functions = install_exact_stage(
        native=native_stage,
        detached=detached,
        function_names=FUNCTION_NAMES,
        dependency_objects=dependencies,
        error_type=MapTargetDistributionBackendError,
    )
    stage_argv = list(arguments.stage_argv)
    if stage_argv and stage_argv[0] == "--":
        stage_argv.pop(0)
    previous_argv = sys.argv
    try:
        sys.argv = [str(reference_path), *stage_argv]
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] target-distribution stage",
            flush=True,
        )
        functions["main"]()
    finally:
        sys.argv = previous_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["MapTargetDistributionBackendError", "main"]
