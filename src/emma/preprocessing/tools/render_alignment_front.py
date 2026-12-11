"""Render the fitted FLAME mesh from the calibrated alignment camera."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image

from emma.algorithms.morphing.optimizer.views.cameras import (
    build_minicam_from_saved_json,
    pick_reference_scene_camera,
)


@torch.no_grad()
def render_front(args):
    from optimization_full_gs_confidence_canonical_mvc import (
        FlameGaussianModel,
        ModelParams,
        OptimizationParams,
        Scene,
        canonical_mvc_load_textured_obj,
        canonical_mvc_render_textured_mesh,
        load_checkpoint,
    )
    from local_renderer import Renderer

    parser = argparse.ArgumentParser(add_help=False)
    model, optimizer = ModelParams(parser), OptimizationParams(parser)
    dataset = model.extract(parser.parse_args([
        "--source_path", args.source_path, "--model_path", str(args.output_dir / "scene_tmp"),
        "--white_background", "--eval", "--bind_to_mesh",
    ]))
    opt = optimizer.extract(parser.parse_args([]))
    Path(dataset.model_path).mkdir(parents=True, exist_ok=True)
    gaussians = FlameGaussianModel(
        dataset.sh_degree, dataset.disable_flame_static_offset, dataset.not_finetune_flame_params
    )
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    load_checkpoint(gaussians, opt, args.checkpoint, different_data=True)

    with np.load(args.vhap_param, allow_pickle=False) as fit:
        for name in ("shape", "static_offset"):
            param = gaussians.flame_param[name]
            value = torch.from_numpy(fit[name]).to(param)
            if value.shape != param.shape and value.shape == (1, *param.shape):
                value = value[0]
            if value.shape != param.shape:
                raise ValueError(f"{name}: fitted shape {value.shape} differs from {param.shape}")
            gaussians.flame_param[name] = value

    with np.load(args.motion_npz, allow_pickle=False) as motion:
        for name in args.motion_fields.split(","):
            if name not in motion or name not in gaussians.flame_param:
                continue
            param = gaussians.flame_param[name]
            value = torch.from_numpy(motion[name]).to(param)
            if value.shape == (1, *param.shape[1:]):
                value = value[0]
            if value.shape != param.shape[1:]:
                raise ValueError(f"{name}: motion shape {value.shape} differs from {param.shape[1:]}")
            gaussians.flame_param[name] = value.expand_as(param).clone()
    if "dynamic_offset" in gaussians.flame_param:
        gaussians.flame_param["dynamic_offset"] = torch.zeros_like(gaussians.flame_param["dynamic_offset"])
    gaussians.select_mesh_by_timestep(args.ga_timestep)

    # The saved synthetic camera was prepended at index 0 of the old view list.
    reference = pick_reference_scene_camera(scene, args.ga_timestep)
    camera, _, _ = build_minicam_from_saved_json(args.front_camera_json, reference)
    mesh = canonical_mvc_load_textured_obj(args.texture_obj, device=gaussians._xyz.device)
    mesh.auto_normal()
    rendered = canonical_mvc_render_textured_mesh(
        Renderer(), mesh, gaussians, camera, bg_white=True, spp=1,
        use_obj_vertices=False, camera_mode="current",
    )
    for name, image in (
        ("mesh_texture_render_00.png", rendered["rgb"]),
        ("bound_mesh_alpha_00.png", rendered["alpha"].repeat(3, 1, 1)),
    ):
        save_image(image.detach().float().cpu().clamp(0, 1), args.output_dir / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source-path", "checkpoint", "vhap-param", "texture-obj",
                   "front-camera-json", "motion-npz", "motion-fields"):
        parser.add_argument(f"--{option}", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ga-timestep", type=int, required=True)
    render_front(parser.parse_args())
