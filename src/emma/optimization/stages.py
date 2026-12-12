"""Run each GPU-intensive pass in a fresh process to release CUDA memory."""

from argparse import Namespace
from types import SimpleNamespace
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from emma.algorithms.morphing.routes.scale import build_scale_routes
from emma.algorithms.morphing.preblend import build_preblend
from emma.algorithms.morphing.subdivision.create_children import subdivide_avatar
from emma.algorithms.morphing.subdivision.select_parents import select_parents
from emma.algorithms.morphing.surface.refine import refine_first_surface
from emma.algorithms.morphing.surface.sh0_finish import finish_sh0
from emma.optimization.context import OptimizationInputs, OptimizationPaths
from emma.optimization.process import publish_stage_receipt, stage_is_current
from emma.optimization.settings import PAPER_SETTINGS
from emma.rendering.multiview import color_targets, load_views


def subdivide_warmup(inputs, paths, views, signature):
    """Keep rendered supervision on the GPU between selection and subdivision."""
    paths_to_check = [paths.selector_parents, paths.mean_radius]
    receipt = paths.stage_receipts / "select.json"
    resume = stage_is_current(receipt, "select", signature, paths_to_check)
    if not resume and any(os.path.lexists(path) for path in (receipt, paths.selector_dir)):
        raise RuntimeError(f"unverified parent selection at {paths.selector_dir}. Choose a fresh --run-id.")
    if os.path.lexists(paths.birth_dir):
        raise RuntimeError(f"unverified subdivision at {paths.birth_dir}. Choose a fresh --run-id.")

    gaussians, cameras, timestep = load_views(views)
    pipeline = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    background = torch.ones(3, device=gaussians._xyz.device)
    policy = PAPER_SETTINGS.variable_children
    if resume:
        print("[EMMA] Reusing parent selection", flush=True)
        selected, radius = (np.load(path, allow_pickle=False) for path in paths_to_check)
        from optimize_character import precompute_mv_pose_mesh_states

        states, base = precompute_mv_pose_mesh_states(gaussians, cameras, timestep)
        targets = color_targets(gaussians, cameras, states, base, pipeline, inputs.target_obj, policy)
    else:
        selected, radius, targets = select_parents(
            gaussians, cameras, timestep, pipeline, background,
            inputs.target_obj, inputs.route_dir, PAPER_SETTINGS.selector, policy,
        )
        paths.selector_dir.mkdir(parents=True, exist_ok=False)
        for path, values in zip(paths_to_check, (selected, radius), strict=True):
            np.save(path, values, allow_pickle=False)
        publish_stage_receipt(
            receipt=receipt, stage_id="select", recipe_fingerprint=signature,
            outputs=paths_to_check, processes=[],
        )
    subdivide_avatar(
        gaussians, targets, timestep, pipeline, background,
        selected_np=selected, mean_radius=radius,
        deformation_path=inputs.subdivision_geometry, policy=policy,
        output_dir=paths.birth_dir, checkpoint_path=paths.birth_checkpoint,
    )


def run_stage(stage: str, inputs: OptimizationInputs, paths: OptimizationPaths, *, selection_signature=None) -> None:
    settings = PAPER_SETTINGS
    camera = settings.camera
    hair = settings.hair_to_skin
    views = dict(
        source_path=str(inputs.source_scene),
        vhap_param=str(inputs.target_param),
        front_image=str(inputs.target_front),
        textured_mesh_obj=str(inputs.target_obj),
        camera_ids=camera.camera_ids,
        expected_view_count=camera.view_count,
        ga_timestep=camera.ga_timestep,
        front_id=camera.front_view_id,
        front_camera_json=str(inputs.front_camera),
        front_motion_npz=str(inputs.neutral_motion),
        motion_fields=camera.motion_fields,
        side_motion_npz=str(inputs.side_motion),
    )
    if stage == "initialize":
        build_preblend(
            source_checkpoint=inputs.checkpoint,
            route_dir=inputs.route_dir, controls_dir=paths.controls_dir,
            output=paths.preblend_checkpoint,
            blend=settings.preblend,
            transport_floor=settings.preblend_transport_floor,
            source_preservation_max=settings.preblend_src_pres_max,
        )
    elif stage == "coverage":
        scale = settings.scale_routes
        build_scale_routes(Namespace(
            **views, checkpoint=str(paths.preblend_checkpoint),
            output_dir=str(paths.scale_dir), route_dir=str(inputs.route_dir),
            pixel_deficit_floor=scale.pixel_floor, face_hit_threshold=scale.hit_threshold,
            face_score_floor=scale.face_floor, normalize_quantile=scale.quantile,
        ))
    elif stage == "subdivide":
        subdivide_warmup(inputs, paths, Namespace(
            **views, checkpoint=str(paths.warmup_checkpoint),
            output_dir=str(paths.root / "subdivision-scene"),
        ), selection_signature)
    elif stage == "appearance":
        finish_sh0(Namespace(
            **views, checkpoint=str(paths.joint_checkpoint), output_dir=str(paths.sh0_dir),
            route_dir=str(paths.joint_routes), save_checkpoint=str(paths.sh0_checkpoint),
            epochs=settings.sh0_epochs, feature_lr=settings.sh0_feature_lr,
            checkpoint_iteration=settings.sh0_checkpoint_iteration,
            mesh_fg_threshold=0.5, current_alpha_threshold=0.8,
            boundary_margin=4, src_pres_hard_threshold=0.5,
        ))
    elif stage in ("refine", "refine-hair"):
        with_hair = stage == "refine-hair"
        refine_first_surface(Namespace(
            **views,
            checkpoint=str(paths.hair_surface_checkpoint if with_hair else paths.sh0_checkpoint),
            expected_source_iteration=hair.surface_iterations if with_hair else settings.sh0_checkpoint_iteration,
            front_reliable_protect_mask=str(inputs.front_reliable_protect_mask),
            output_dir=str(paths.first_surface_dir),
            joint_checkpoint=str(paths.final_checkpoint),
        ), settings.first_surface)
    else:
        raise ValueError(f"unknown morphing stage: {stage}")


if __name__ == "__main__":
    stage, *options = sys.argv[1:]
    inputs, paths = json.loads(os.environ["EMMA_OPTIMIZATION_INPUTS"])
    run_stage(stage, OptimizationInputs(**{key: Path(value) for key, value in inputs.items()}),
              OptimizationPaths(**{key: Path(value) for key, value in paths.items()}),
              selection_signature=options[0] if options else None)
