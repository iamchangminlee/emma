"""Build calibrated side-view supervision from the textured target and source avatar."""

from typing import NamedTuple

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from local_renderer import Renderer
from optimization_full_gs_confidence_canonical_mvc import (
    canonical_mvc_load_textured_obj,
    canonical_mvc_render_textured_mesh,
    render_precomputed_color_tensor,
    render_gaussian_alpha_map,
)
from scene import FlameGaussianModel

from emma.algorithms.morphing.objectives.multiview.masks import alpha_edge, resize_to_view
from emma.algorithms.morphing.optimizer.rig.checkpoint import load_checkpoint


class SideTarget(NamedTuple):
    rgb: torch.Tensor
    mesh: torch.Tensor
    edge: torch.Tensor
    pixel_count: torch.Tensor
    trust: torch.Tensor | None
    alpha_floor: torch.Tensor | None
    coverage: torch.Tensor | None


def frontal_target(path, camera):
    with Image.open(path) as image:
        portrait = image.convert("RGB")
    size = (int(camera.image_width), int(camera.image_height))
    if portrait.size != size:
        portrait = portrait.resize(size, Image.Resampling.LANCZOS)
    return to_tensor(portrait).cuda()


def source_reference(dataset, opt, scene, checkpoint):
    """Use the original FLAME geometry for the source coverage floor."""
    model = FlameGaussianModel(
        dataset.sh_degree, dataset.disable_flame_static_offset, dataset.not_finetune_flame_params
    )
    info = scene.scene_info
    model.load_meshes(info.train_meshes, info.test_meshes, info.tgt_train_meshes, info.tgt_test_meshes)
    model.create_from_pcd(info.point_cloud, scene.cameras_extent)
    load_checkpoint(model, opt, checkpoint, different_data=True)
    return model


def project_mask(gaussians, camera, scores, pipe):
    colors = scores[:, None].expand(-1, 3).contiguous()
    black = colors.new_zeros(3)
    rgb = render_precomputed_color_tensor(gaussians, camera, colors, black, pipe)
    return rgb.clamp(0.0, 1.0).mean(dim=0, keepdim=True)


def side_target(rendered, size, trust, source_alpha, preserve, args):
    """Align the fixed supervision once, preserving the original target quantization."""
    def align(image):
        return resize_to_view(image.half().float(), size)

    rgb = align(rendered["rgb"])
    mesh = align(rendered["alpha"]).clamp(0, 1)
    if trust is not None:
        trust = align(trust).clamp(0, 1)

    floor = coverage = None
    if source_alpha is not None:
        source = align(source_alpha).clamp(0, 1)
        floor = source * args.canonical_mvc_source_alpha_floor
        threshold = args.canonical_mvc_source_alpha_floor_threshold
        softness = max(args.canonical_mvc_source_alpha_floor_softness, 1e-6)
        t = ((source - threshold) / softness).clamp(0, 1)
        coverage = t * t * (3.0 - 2.0 * t) * mesh * align(preserve).clamp(0, 1)
        coverage = coverage.clamp(0, 1)
    return SideTarget(rgb, mesh, alpha_edge(mesh), mesh.new_tensor(mesh.numel()), trust, floor, coverage)


@torch.no_grad()
def build_side_targets(ga, gaussians, views, states, base, pipe, args, routes, source):
    """Keep index zero for the portrait. Render only the remaining cameras."""
    mesh = canonical_mvc_load_textured_obj(args.textured_mesh_obj, device=gaussians._xyz.device)
    renderer = Renderer()
    if source is not None:
        source_states, _ = ga.precompute_mv_pose_mesh_states(source, views, args.ga_timestep)
    trust = routes.get("tgt_app")
    if args.stage == "hair-appearance":
        trust = routes["app_edit"]

    targets = [None]
    for index in range(1, len(views)):
        camera = views[index][1]
        ga.apply_cached_flame_mesh_state(gaussians, states[index])
        rendered = canonical_mvc_render_textured_mesh(
            renderer, mesh, gaussians, camera, bg_white=True, spp=1,
            use_obj_vertices=False, camera_mode="current",
        )
        mask = project_mask(gaussians, camera, trust, pipe) if trust is not None else None
        source_alpha = preserve = None
        if source is not None:
            ga.apply_cached_flame_mesh_state(source, source_states[index])
            source_alpha = render_gaussian_alpha_map(source, camera, pipe)
            preserve = project_mask(gaussians, camera, routes["source_alpha_preserve"], pipe)
        size = (int(camera.image_height), int(camera.image_width))
        targets.append(side_target(rendered, size, mask, source_alpha, preserve, args))
    ga.apply_cached_flame_mesh_state(gaussians, base)
    return targets
