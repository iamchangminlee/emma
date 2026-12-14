"""Load and render a FLAME-bound Gaussian avatar."""

from __future__ import annotations

import argparse
import math

import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from emma.algorithms.morphing.optimizer.rig.checkpoint import load_checkpoint
from emma.external.gaussian_avatar import gaussian_avatar_module
from emma.rendering.flame import apply_fitted_flame

from scene import Scene
from scene.flame_gaussian_model import FlameGaussianModel

_arguments = gaussian_avatar_module("arguments")


def load_gaussian_model(
    *, checkpoint, source_path, vhap_param=None, expected_iteration=None,
    separate_splits=False,
):
    """Restore one bound avatar and optionally apply the fitted identity for rendering."""
    parser = argparse.ArgumentParser(add_help=False)
    model = _arguments.ModelParams(parser)
    optimization = _arguments.OptimizationParams(parser)
    args = parser.parse_args([])
    args.source_path = str(source_path)
    args.images = "images"
    args.eval = separate_splits
    args.resolution = -1
    args.data_device = "cuda"
    args.white_background = True
    dataset = model.extract(args)
    opt = optimization.extract(args)
    dataset.bind_to_mesh = True
    gaussians = FlameGaussianModel(dataset.sh_degree, dataset.disable_flame_static_offset, dataset.not_finetune_flame_params, n_shape=300)
    scene = Scene(dataset, gaussians, load_iteration=None, shuffle=separate_splits)
    load_checkpoint(gaussians, opt, checkpoint, different_data=True, expected_iteration=expected_iteration)
    if vhap_param:
        apply_fitted_flame(gaussians, vhap_param)
    return gaussians, scene


def render(camera, gaussians, background, *, colors=None):
    """Rasterize SH appearance or explicit per-Gaussian colors with the same bindings."""
    settings = GaussianRasterizationSettings(
        image_height=int(camera.image_height),
        image_width=int(camera.image_width),
        tanfovx=math.tan(camera.FoVx * 0.5),
        tanfovy=math.tan(camera.FoVy * 0.5),
        bg=background,
        scale_modifier=1.0,
        viewmatrix=camera.world_view_transform.cuda(),
        projmatrix=camera.full_proj_transform.cuda(),
        sh_degree=gaussians.active_sh_degree,
        campos=camera.camera_center.cuda(),
        prefiltered=False,
        debug=False,
    )
    xyz = gaussians.get_xyz
    image, radii, _, ids, weights = GaussianRasterizer(raster_settings=settings)(
        means3D=xyz, means2D=torch.zeros_like(xyz),
        shs=gaussians.get_features if colors is None else None,
        colors_precomp=colors, opacities=gaussians.get_opacity,
        scales=gaussians.get_scaling, rotations=gaussians.get_rotation,
        cov3D_precomp=None,
    )
    return {"render": image, "radii": radii, "gs_render_id": ids, "gs_render_alphaT": weights}


def render_gaussian_alpha_map(gaussians, camera):
    colors = torch.ones_like(gaussians._xyz)
    rgb = render(camera, gaussians, colors.new_zeros(3), colors=colors)["render"]
    return rgb.clamp(0, 1).mean(dim=0, keepdim=True).clamp(0, 1)
