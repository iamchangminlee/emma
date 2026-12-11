"""Run each GPU-intensive pass in a fresh process to release CUDA memory."""

from argparse import Namespace
import json
import os
from pathlib import Path
import sys
from dataclasses import asdict

from emma.algorithms.editability.routes.scale import build_scale_routes
from emma.algorithms.morphing.preblend import build_preblend
from emma.algorithms.morphing.subdivision.create_children import build_child_birth
from emma.algorithms.morphing.subdivision.select_parents import build_parent_selection
from emma.algorithms.morphing.surface.hair_normals import snap_hair_family_normal
from emma.algorithms.morphing.surface.hair_routes import build_hair_routes
from emma.algorithms.morphing.surface.refine import refine_first_surface
from emma.algorithms.morphing.surface.sh0_finish import finish_sh0
from emma.optimization.context import OptimizationInputs, OptimizationPaths
from emma.optimization.settings import PAPER_SETTINGS


def run_stage(stage: str, inputs: OptimizationInputs, paths: OptimizationPaths) -> None:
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
        front_motion_fields=camera.motion_fields,
        side_motion_npz=str(inputs.side_motion),
        side_motion_fields=camera.motion_fields,
    )
    if stage == "initialize":
        build_preblend(
            source_checkpoint=inputs.checkpoint,
            target_local=paths.controls_dir / "gaussian_splat_transport_target_local.npy",
            transport_mask=paths.controls_dir / "gaussian_splat_transport_mask.npy",
            source_preservation_mask=inputs.route_dir / "gaussian_src_pres.npy",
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
    elif stage == "select":
        selector = settings.selector
        build_parent_selection(Namespace(
            **views, **asdict(selector), checkpoint=str(paths.warmup_checkpoint),
            output_dir=str(paths.selector_dir), route_dir=str(paths.warmup_routes),
            children_per_parent=selector.selector_children_per_parent,
            safety_max_parents=selector.audit_max_parents,
            parent_overflow_policy=selector.overflow_policy,
            mesh_fg_threshold=0.5, current_alpha_threshold=0.8, boundary_margin=4,
            detail_kernel=9, residual_scale=0.06, detail_scale=0.025,
            min_layer_weight=0.002, view_hit_signal=0.15,
            src_pres_threshold=0.5, tgt_app_threshold=0.5,
        ))
    elif stage == "subdivide":
        build_child_birth(Namespace(
            **views, **asdict(settings.variable_children),
            checkpoint=paths.warmup_checkpoint, output_dir=paths.birth_dir,
            selected_parents=paths.selector_parents, mean_radius=paths.mean_radius,
            deformation_route=inputs.subdivision_geometry,
            save_checkpoint=paths.birth_checkpoint,
        ))
    elif stage == "appearance":
        finish_sh0(Namespace(
            **views, checkpoint=str(paths.joint_checkpoint), output_dir=str(paths.sh0_dir),
            route_dir=str(paths.joint_routes), save_checkpoint=str(paths.sh0_checkpoint),
            epochs=settings.sh0_epochs, feature_lr=settings.sh0_feature_lr,
            checkpoint_iteration=settings.sh0_checkpoint_iteration,
            mesh_fg_threshold=0.5, current_alpha_threshold=0.8,
            boundary_margin=4, src_pres_hard_threshold=0.5,
        ))
    elif stage == "hair-mask":
        build_hair_routes(
            checkpoint=paths.sh0_checkpoint, route_dir=paths.joint_routes,
            parent_indices=paths.selector_parents, output_dir=paths.hair_dir,
            children_per_parent=hair.inherited_children_per_parent,
            minimum_family_count=hair.minimum_family_count,
        )
    elif stage == "hair-normals":
        snap_hair_family_normal(
            checkpoint=paths.hair_appearance_checkpoint,
            family_mask_path=paths.hair_family_mask,
            output_checkpoint=paths.hair_normal_checkpoint,
            summary_path=paths.hair_normal_summary,
            max_abs_normal_distance=hair.normal_snap_max_abs_distance,
        )
    elif stage in ("refine", "refine-hair"):
        with_hair = stage == "refine-hair"
        refine_first_surface(Namespace(
            **views, **asdict(settings.first_surface),
            checkpoint=str(paths.hair_surface_checkpoint if with_hair else paths.sh0_checkpoint),
            expected_source_iteration=hair.surface_iterations if with_hair else settings.sh0_checkpoint_iteration,
            front_reliable_protect_mask=str(inputs.front_reliable_protect_mask),
            template_mesh=str(inputs.target_template), output_dir=str(paths.first_surface_dir),
            joint_checkpoint=str(paths.final_checkpoint),
        ))
    else:
        raise ValueError(f"unknown morphing stage: {stage}")


if __name__ == "__main__":
    stage, = sys.argv[1:]
    inputs, paths = json.loads(os.environ["EMMA_OPTIMIZATION_INPUTS"])
    run_stage(stage, OptimizationInputs(**{key: Path(value) for key, value in inputs.items()}),
              OptimizationPaths(**{key: Path(value) for key, value in paths.items()}))
