"""Load a frozen source reference for appearance and alpha preservation."""

from __future__ import annotations

from emma.algorithms.morphing.optimizer.rig.checkpoint import load_checkpoint
from emma.rendering.flame import (
    replace_flame_shape_static_from_npz,
    replace_flame_template_with_obj,
)
from scene import FlameGaussianModel, GaussianModel


def build_mv_source_guidance_reference(args, dataset, opt, scene):
    checkpoint = str(getattr(args, "mv_source_guidance_reference_checkpoint", "") or "")
    if not checkpoint:
        return None

    return _source_reference(
        args, dataset, opt, scene, checkpoint,
        args.mv_source_guidance_reference_use_current_template,
    )


def _source_reference(args, dataset, opt, scene, checkpoint, use_current_template):
    if dataset.bind_to_mesh:
        reference_gaussians = FlameGaussianModel(
            dataset.sh_degree,
            dataset.disable_flame_static_offset,
            dataset.not_finetune_flame_params,
        )
        reference_gaussians.load_meshes(
            scene.scene_info.train_meshes,
            scene.scene_info.test_meshes,
            scene.scene_info.tgt_train_meshes,
            scene.scene_info.tgt_test_meshes,
        )
    else:
        reference_gaussians = GaussianModel(dataset.sh_degree)

    reference_gaussians.create_from_pcd(scene.scene_info.point_cloud, scene.cameras_extent)
    load_checkpoint(reference_gaussians, opt, checkpoint, args.different_data)
    if dataset.bind_to_mesh and use_current_template:
        if args.vhap_canonical_flame_param:
            replace_flame_shape_static_from_npz(reference_gaussians, args.vhap_canonical_flame_param)
        elif args.vhap_template_mesh:
            replace_flame_template_with_obj(
                reference_gaussians,
                args.vhap_template_mesh,
                zero_shape_and_static_offset=args.vhap_template_zero_shape_static,
                zero_motion=args.vhap_template_zero_motion,
            )

    ref_optimizer = getattr(reference_gaussians, "optimizer", None)
    if ref_optimizer is not None:
        for group in ref_optimizer.param_groups:
            for param in group.get("params", []):
                param.requires_grad_(False)

    return reference_gaussians


def build_canonical_mvc_source_alpha_reference(args, dataset, opt, scene):
    checkpoint = str(getattr(args, "canonical_mvc_source_alpha_reference_checkpoint", "") or "")
    if not checkpoint:
        return None
    return _source_reference(
        args, dataset, opt, scene, checkpoint,
        bool(getattr(args, "canonical_mvc_source_alpha_reference_use_current_template", False)),
    )
