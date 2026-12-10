"""Backend for the detached mesh-render stage."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from typing import Sequence

from emma.paths import EMMS_DEPENDENCY_SOURCE_ROOT
from emma.algorithms.editability.target import mesh_render as native_stage
from emma.algorithms.editability.target.mesh_depth import (
    install_mesh_depth_raster,
)
from emma.algorithms.editability.adapters.mesh_dependencies import (
    install_mesh_dependencies,
)
from emma.algorithms.editability.adapters.multiview import (
    install_canonical_multiview,
)
from emma.algorithms.editability.adapters.multiview_dependencies import (
    install_multiview_dependencies,
)
from emma.algorithms.editability.adapters.stage import install_exact_stage


class MapMeshRenderBackendError(RuntimeError):
    """Raised when the mesh-render backend cannot bind exactly."""


REFERENCE_SCRIPT = EMMS_DEPENDENCY_SOURCE_ROOT / (
    "emms-scientific-runtime-v1-adbd99b82822467dc326/ems4d/tools/"
    "render_mesh_views.py"
)
FUNCTION_NAMES = (
    "install_threestudio_stub",
    "parse_args",
    "build_ga_args",
    "pil_from_tensor",
    "depth_to_rgb",
    "copy_shape_static_from_vhap",
    "apply_single_motion_npz",
    "make_contact_sheet",
    "main",
)


def _load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_emms_detached_mesh_render", path
    )
    if spec is None or spec.loader is None:
        raise MapMeshRenderBackendError(
            f"cannot load mesh-render reference stage: {path}"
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
        raise MapMeshRenderBackendError(
            f"unexpected mesh-render reference script: {reference_path}"
        )
    detached = _load(reference_path)
    install_multiview_dependencies(detached)
    install_canonical_multiview(detached)
    install_mesh_depth_raster(detached)
    install_mesh_dependencies(detached)
    dependencies = {
        "argparse": detached.argparse,
        "json": detached.json,
        "sys": detached.sys,
        "types": detached.types,
        "ArgumentParser": detached.ArgumentParser,
        "Path": detached.Path,
        "np": detached.np,
        "torch": detached.torch,
        "Image": detached.Image,
        "ImageDraw": detached.ImageDraw,
        "ModelParams": detached.ModelParams,
        "OptimizationParams": detached.OptimizationParams,
        "PipelineParams": detached.PipelineParams,
        "FlameGaussianModel": detached.FlameGaussianModel,
        "Scene": detached.Scene,
        "CanonicalMVCTextureRenderer": detached.CanonicalMVCTextureRenderer,
        "build_ga_scene_multiview_items": detached.build_ga_scene_multiview_items,
        "canonical_mvc_load_textured_obj": detached.canonical_mvc_load_textured_obj,
        "canonical_mvc_render_textured_mesh": detached.canonical_mvc_render_textured_mesh,
        "cpu_camera_from_minicam": detached.cpu_camera_from_minicam,
        "load_checkpoint": detached.load_checkpoint,
        "load_rgb_tensor_resized": detached.load_rgb_tensor_resized,
        "rasterize_mesh_depth_cpu": detached.rasterize_mesh_depth_cpu,
        "replace_flame_template_with_obj": detached.replace_flame_template_with_obj,
        "save_image": detached.save_image,
    }
    functions = install_exact_stage(
        native=native_stage,
        detached=detached,
        function_names=FUNCTION_NAMES,
        dependency_objects=dependencies,
        error_type=MapMeshRenderBackendError,
    )
    stage_argv = list(arguments.stage_argv)
    if stage_argv and stage_argv[0] == "--":
        stage_argv.pop(0)
    previous_argv = sys.argv
    try:
        sys.argv = [str(reference_path), *stage_argv]
        print("[EMMS-NATIVE-MAP-OVERRIDE] mesh-depth raster", flush=True)
        print(
            "[EMMS-NATIVE-MAP-OVERRIDE] mesh dependencies",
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
        print("[EMMS-NATIVE-MAP-OVERRIDE] mesh-render stage", flush=True)
        functions["main"]()
    finally:
        sys.argv = previous_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["MapMeshRenderBackendError", "main"]
