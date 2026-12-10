"""Load a GaussianAvatars checkpoint and its FLAME motion for rendering."""

from __future__ import annotations

from pathlib import Path

from emma.algorithms.morphing.optimizer.rig.checkpoint import load_checkpoint
from emma.rendering.dataset_args import build_dummy_args_for_extract
from emma.rendering.flame_identity import replace_flame_shape_static_from_npz
from emma.rendering.flame_motion import apply_external_flame_motion_fields
from emma.rendering.flame_template import replace_flame_template_with_obj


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


__all__ = ["load_gaussian_model", "zero_dynamic_offsets"]
