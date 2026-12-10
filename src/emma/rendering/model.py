"""Load a GaussianAvatar model for rendering."""

from __future__ import annotations

import argparse
from pathlib import Path

from emma.algorithms.morphing.optimizer.rig.checkpoint import load_checkpoint
from emma.external.gaussian_avatar import gaussian_avatar_module
from emma.rendering.flame import (
    apply_external_flame_motion_fields,
    replace_flame_shape_static_from_npz,
    replace_flame_template_with_obj,
)

FlameGaussianModel = None
Scene = None

try:
    from scene import Scene
    from scene.flame_gaussian_model import FlameGaussianModel
except ImportError:
    # Keep control-plane/unit imports available outside the scientific runtime.
    pass


def load_gaussian_model(args):
    dataset, opt = build_dummy_args_for_extract(args.source_path, str(Path(args.out_dir) / "_dummy_scene"))
    dataset.bind_to_mesh = True
    Path(dataset.model_path).mkdir(parents=True, exist_ok=True)
    gaussians = FlameGaussianModel(dataset.sh_degree, dataset.disable_flame_static_offset, dataset.not_finetune_flame_params, n_shape=300)
    scene = Scene(dataset, gaussians, load_iteration=None, shuffle=False)
    load_checkpoint(gaussians, opt, args.checkpoint, different_data=True)
    if getattr(args, "vhap_param", ""):
        replace_flame_shape_static_from_npz(gaussians, args.vhap_param)
        gaussians.select_mesh_by_timestep(0)
    elif args.vhap_template_mesh:
        replace_flame_template_with_obj(
            gaussians,
            args.vhap_template_mesh,
            zero_shape_and_static_offset=True,
            zero_motion=True,
        )
    if getattr(args, "flame_motion_source_dir", ""):
        apply_external_flame_motion_fields(
            gaussians,
            args.flame_motion_source_dir,
            args.flame_motion_fields,
        )
    return gaussians, scene


def zero_dynamic_offsets(gaussians, frame_count):
    """Play the tracked FLAME motion without learned per-frame offsets."""
    import torch

    if "dynamic_offset" in gaussians.flame_param:
        with torch.no_grad():
            gaussians.flame_param["dynamic_offset"][:frame_count].zero_()
            gaussians.flame_param_orig = {
                key: value.detach().clone() for key, value in gaussians.flame_param.items()
            }
            gaussians.select_mesh_by_timestep(0)


def build_dummy_args_for_extract(source_path: str, model_path: str):
    parser = argparse.ArgumentParser(add_help=False)
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    args = parser.parse_args([])

    args.source_path = source_path
    args.model_path = model_path
    args.images = "images"
    args.eval = False
    args.resolution = -1
    args.data_device = "cuda"
    args.white_background = True

    dataset = lp.extract(args)
    opt = op.extract(args)
    return dataset, opt


ARGUMENTS_SHA256 = "7612e50ef71718095133d8d1c791669243acb4d5568c192535b58b829790d492"
_arguments = gaussian_avatar_module("arguments", sha256=ARGUMENTS_SHA256)

GroupParams = _arguments.GroupParams
ParamGroup = _arguments.ParamGroup
ModelParams = _arguments.ModelParams
OptimizationParams = _arguments.OptimizationParams
