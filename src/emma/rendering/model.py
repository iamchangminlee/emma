"""Load a GaussianAvatar model for rendering."""

from __future__ import annotations

import argparse
from pathlib import Path

from emma.algorithms.morphing.optimizer.rig.checkpoint import load_checkpoint
from emma.external.gaussian_avatar import gaussian_avatar_module
from emma.rendering.flame import (
    apply_external_flame_motion_fields,
    replace_flame_shape_static_from_npz,
)

from scene import Scene
from scene.flame_gaussian_model import FlameGaussianModel

render = gaussian_avatar_module("gaussian_renderer").render
_arguments = gaussian_avatar_module("arguments")


def load_gaussian_model(
    *, checkpoint, source_path, out_dir, vhap_param=None, motion_dir=None, expected_iteration=None,
    separate_splits=False,
):
    """Restore one bound avatar and optionally apply the fitted identity or an animation."""
    parser = argparse.ArgumentParser(add_help=False)
    model = _arguments.ModelParams(parser)
    optimization = _arguments.OptimizationParams(parser)
    args = parser.parse_args([])
    args.source_path = str(source_path)
    args.model_path = str(Path(out_dir) / "_dummy_scene")
    args.images = "images"
    args.eval = separate_splits
    args.resolution = -1
    args.data_device = "cuda"
    args.white_background = True
    dataset = model.extract(args)
    opt = optimization.extract(args)
    dataset.bind_to_mesh = True
    Path(dataset.model_path).mkdir(parents=True, exist_ok=True)
    gaussians = FlameGaussianModel(dataset.sh_degree, dataset.disable_flame_static_offset, dataset.not_finetune_flame_params, n_shape=300)
    scene = Scene(dataset, gaussians, load_iteration=None, shuffle=separate_splits)
    load_checkpoint(gaussians, opt, checkpoint, different_data=True, expected_iteration=expected_iteration)
    if vhap_param:
        replace_flame_shape_static_from_npz(gaussians, vhap_param)
    if motion_dir:
        from emma.inputs.animation import EXACT_MOTION_FIELDS

        apply_external_flame_motion_fields(gaussians, motion_dir, ",".join(EXACT_MOTION_FIELDS))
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
