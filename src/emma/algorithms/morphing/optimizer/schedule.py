"""Set up the neutral-state optimizer and its four paper stages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from emma.algorithms.morphing.optimizer.options import (
    OptimizerInputs,
    resolve_route_paths,
    validate_inputs,
)
from emma.optimization.context import OptimizationContext
from emma.optimization.settings import PAPER_SETTINGS
from emma.optimization.process import PYTHON
from emma.runtime.gpu import SCIENTIFIC_RUNTIME


def neutral_settings(inputs: OptimizerInputs, iterations: int) -> dict:
    """Common renderer, view, loss and gradient settings for all four passes."""
    routes = inputs.routes
    animation_dir = SCIENTIFIC_RUNTIME / "assets" / "animation" / f"{inputs.identity}_EMO1_dummy"
    return dict(
        source_path=str(inputs.source_scene),
        model_path=str(inputs.model_path),
        checkpoint=str(inputs.initial_checkpoint),
        white_background=True,
        eval=True,
        bind_to_mesh=True,
        different_data=True,
        quiet=True,
        vhap_template_mesh=str(inputs.template_obj),
        vhap_canonical_flame_param=str(inputs.target_param),
        vhap_template_zero_shape_static=True,
        vhap_template_zero_motion=True,
        flame_motion_source_dir=str(inputs.flame_motion_dir),
        flame_motion_fields=str(inputs.motion_fields),
        mv_camera_source='ga_scene',
        ga_mv_camera_ids=str(inputs.camera_ids),
        ga_mv_front_camera_ids=str(inputs.front_camera_ids),
        ga_mv_front_gt_path=str(inputs.front_gt),
        ga_mv_extra_front_camera_json=str(inputs.front_camera_json),
        ga_mv_front_motion_npz=str(inputs.front_motion_npz),
        ga_mv_front_motion_fields=str(inputs.motion_fields),
        ga_mv_side_motion_npz=str(inputs.side_motion_npz),
        ga_mv_side_motion_fields=str(inputs.motion_fields),
        max_views=inputs.view_count,
        view_batch_size=inputs.view_count,
        vis_num_views=inputs.view_count,
        use_mv_global_pose=True,
        soap_animation_dir=str(animation_dir),
        skip_animation=True,
        soap_iterations=iterations,
        save_interval=iterations,
        vis_interval=iterations,
        debug_render_mesh_strip=True,
        fix_gs_number=True,
        freeze_gs_sh_rest=True,
        force_active_sh_degree=0,
        disable_sh_degree_increment=True,
        use_canonical_mvc=True,
        canonical_mvc_start_iter=1,
        canonical_mvc_front_indices=str(inputs.canonical_front_indices),
        canonical_mvc_front_photo_weight=3.4,
        canonical_mvc_front_focus_weight=4.0,
        canonical_mvc_front_focus_gap_boost=2.0,
        canonical_mvc_sil_weight=0.0,
        canonical_mvc_depth_weight=0.0,
        canonical_mvc_normal_weight=0.0,
        canonical_mvc_rgb_weight=0.0,
        canonical_mvc_side_photo_weight=0.0,
        canonical_mvc_textured_mesh_obj=str(inputs.target_texture_obj),
        canonical_mvc_textured_mesh_camera_mode='current',
        canonical_mvc_mesh_alpha_source='textured',

        # Textured mesh supervision.
        canonical_mvc_mesh_sil_weight=1.0,
        canonical_mvc_mesh_sil_mask_floor=1.0,
        canonical_mvc_mesh_edge_weight=0.12,
        canonical_mvc_mesh_outside_weight=1.0,
        canonical_mvc_mesh_outside_band_dilate=0,
        canonical_mvc_mesh_outside_band_floor=0.0,
        canonical_mvc_mesh_outside_power=1.0,
        canonical_mvc_mesh_outside_alpha_power=1.0,
        canonical_mvc_mesh_outside_smooth=0,
        canonical_mvc_mesh_outside_mask_floor=0.0,
        runtime_mesh_outside_opacity_weight=0.0,
        runtime_mesh_outside_ratio_floor=0.9,
        runtime_mesh_outside_mass_floor=0.05,
        runtime_mesh_outside_opacity_cap=0.05,
        runtime_mesh_outside_hard_cap_interval=0,
        runtime_mesh_outside_hard_cap_src_pres_max=0.25,
        runtime_mesh_outside_hard_cap_geo_max=1.0,
        runtime_mesh_outside_geometry_interval=25,
        runtime_mesh_outside_geometry_ratio_floor=0.9,
        runtime_mesh_outside_geometry_xyz_ratio_floor=0.9,
        runtime_mesh_outside_geometry_xyz_blend=0.0,
        runtime_mesh_outside_geometry_scale_decay=1.0,
        runtime_mesh_outside_geometry_src_pres_max=1.0,
        runtime_mesh_outside_geometry_fallback_scale_max=0.0,
        runtime_mesh_outside_geometry_fallback_ratio_floor=0.9,
        runtime_mesh_outside_geometry_fallback_force_ratio_floor=0.9,
        runtime_mesh_outside_geometry_fallback_src_pres_max=0.25,
        runtime_mesh_outside_geometry_fallback_start_iter=150,
        runtime_mesh_outside_geometry_fallback_opacity_cap=0.001,
        runtime_mesh_disconnected_alpha_threshold=0.02,
        runtime_mesh_disconnected_src_pres_max=0.25,
        canonical_mvc_mesh_rgb_weight=0.8,
        canonical_mvc_mesh_rgb_ssim_weight=0.0,
        canonical_mvc_mesh_rgb_gradient_weight=0.2,
        canonical_mvc_mesh_rgb_spurious_gradient_weight=0.0,
        canonical_mvc_mesh_rgb_spurious_gradient_margin=0.01,
        canonical_mvc_mesh_rgb_lowpass_kernel=1,
        gaussian_route_src_pres_path=str(routes['src_pres']),
        gaussian_route_geo_edit_path=str(routes['geo_edit']),
        gaussian_route_app_edit_path=str(routes['app_edit']),
        gaussian_route_opacity_edit_path=str(routes['opacity_edit']),
        gaussian_route_scale_expand_path=str(routes['scale_expand']),
        gaussian_route_scale_shrink_path=str(routes['scale_shrink']),
        gaussian_route_src_pres_hard_threshold=0.5,
        gaussian_route_geo_floor=0.15,
        gaussian_route_app_floor=0.1,
        gaussian_route_opacity_floor=0.25,
        gaussian_route_grad_log_interval=100,
        canonical_mvc_log_interval=100,
        canonical_mvc_src_pres_gaussian_mask_path=str(routes['src_pres']),
        canonical_mvc_source_alpha_floor_weight=0.08,
        canonical_mvc_source_alpha_floor=0.96,
        canonical_mvc_source_alpha_floor_threshold=0.04,
        canonical_mvc_source_alpha_floor_softness=0.12,
        canonical_mvc_source_alpha_reference_checkpoint=str(inputs.source_checkpoint),
        canonical_mvc_source_alpha_preserve_gaussian_mask_path=str(routes['source_alpha_preserve']),
        canonical_mvc_source_alpha_preserve_floor=0.0,
        use_per_gaussian_route_gradients=True,
        cache_mv_pose_mesh_states=True,
        canonical_mvc_cache_targets_on_gpu=True,
        fast_skip_unused_render_outputs=True,
        fast_preserve_pose_cache_restore=True,
        fast_defer_monitor_stats=True,
        fast_skip_zero_weight_prep=True,
        fast_skip_routecore_diagnostics=True,
    )


def morphing_settings(inputs: OptimizerInputs) -> dict:
    """Apply local anchors and distribution priors to warmup and joint fitting."""
    routes = inputs.routes
    prior = inputs.distribution_prior_dir
    return dict(
        use_human_distribution_prior=True,
        use_source_anchor=True,
        freeze_gs_opacity=True,
        canonical_mvc_mesh_rgb_features_only=True,
        canonical_mvc_mesh_rgb_gaussian_mask_path=str(routes["tgt_app"]),
        canonical_mvc_mesh_rgb_gaussian_mask_pad_value=0.0,
        runtime_mesh_disconnected_only=True,
        human_distribution_color_dev_weight=0.012,
        human_distribution_color_dev_ratio=1.2,
        human_distribution_color_dev_margin=0.05,
        human_distribution_residual_moment_weight=0.01,
        human_distribution_xyz_residual_weight=0.05,
        human_distribution_xyz_residual_margin=0.020,
        human_distribution_prior_dir=str(prior),
        human_distribution_geo_edit_map_path=str(routes['geo_edit']),
        human_distribution_app_edit_map_path=str(routes['app_edit']),
        human_distribution_opacity_edit_map_path=str(routes['opacity_edit']),
        human_distribution_opacity_edit_suppress=1.0,
        human_distribution_scale_geo_suppress=0.0,
        human_distribution_moment_edit_suppress=1.0,
        human_distribution_support_neighbor_weight=0.0,
        human_distribution_prior_weight_floor=0.0,
        human_distribution_opacity_floor_weight=0.04,
        human_distribution_opacity_floor_ratio=0.9,
        human_distribution_opacity_floor_margin=0.015,
        human_distribution_opacity_source_threshold=0.15,
        human_distribution_opacity_moment_weight=0.01,
        human_distribution_scale_cap_weight=0.05,
        human_distribution_scale_cap_ratio=1.2,
        human_distribution_scale_cap_margin=0.015,
        human_distribution_scale_axis_cap_weight=0.08,
        human_distribution_scale_axis_cap_ratio=1.35,
        human_distribution_scale_axis_cap_margin=0.02,
        human_distribution_scale_moment_weight=0.01,
        human_distribution_bright_low_op_weight=0.0,
        human_distribution_gray_low_op_weight=0.0,
        human_distribution_risk_moment_weight=0.0,
        human_distribution_log_interval=100,
        source_anchor_lambda_xyz=0.02,
        source_anchor_lambda_scale=0.0,
        source_anchor_lambda_rotation=0.008,
        source_anchor_lambda_opacity=0.0,
        source_anchor_lambda_features=0.0,
        source_anchor_xyz_threshold=0.2,
        source_anchor_rotation_threshold=0.15,
        source_anchor_edit_signal='edit_map',
        source_anchor_edit_floor=0.1,
        source_anchor_edit_ceil=0.8,
        source_anchor_edit_power=1.0,
        source_anchor_min_preserve=0.03,
        source_anchor_geo_min_preserve=0.03,
        source_anchor_preserve_map_path=str(prior / "source_distribution_weight.npy"),
        source_anchor_preserve_mask_floor=0.0,
        source_anchor_geo_edit_map_path=str(routes['geo_edit']),
        source_anchor_app_edit_map_path=str(routes['app_edit']),
        source_anchor_opacity_edit_map_path=str(routes['opacity_edit']),
    )


def hair_settings(inputs: OptimizerInputs, *, surface: bool) -> dict:
    """Fit the appearance first, then opacity and shape, where hair recedes."""
    hair = PAPER_SETTINGS.hair_to_skin
    settings = dict(
        gaussian_route_geo_floor=0.0,
        gaussian_route_app_floor=0.0,
        gaussian_route_opacity_floor=0.0,
        gaussian_route_grad_log_interval=25,
        canonical_mvc_log_interval=25,
        canonical_mvc_source_alpha_floor_weight=0.0,
        canonical_mvc_mesh_rgb_weight=1.0,
        runtime_mesh_outside_geometry_interval=0,
        runtime_mesh_outside_geometry_fallback_start_iter=0,
        runtime_mesh_outside_geometry_fallback_opacity_cap=0.03,
        runtime_mesh_disconnected_alpha_threshold=0.0,
        runtime_mesh_disconnected_src_pres_max=-1.0,
    )
    if surface:
        settings.update(
            canonical_mvc_mesh_rgb_gaussian_mask_pad_value=1.0,
            feature_lr=hair.surface_feature_lr,
            opacity_lr=hair.surface_opacity_lr,
            scaling_lr=hair.surface_scaling_lr,
            rotation_lr=hair.surface_rotation_lr,
            freeze_gs_xyz=True,
        )
    else:
        settings.update(
            canonical_mvc_mesh_rgb_gaussian_mask_path=str(inputs.routes["app_edit"]),
            canonical_mvc_mesh_rgb_gaussian_mask_pad_value=0.0,
            feature_lr=hair.appearance_feature_lr,
            opacity_lr=hair.appearance_opacity_lr,
            freeze_gs_spatial=True,
        )
    return settings


@dataclass(frozen=True)
class OptimizerStage:
    stage_name: str
    inputs: OptimizerInputs
    iterations: int

    @property
    def settings(self) -> dict:
        validate_inputs(self.inputs)
        settings = neutral_settings(self.inputs, self.iterations)
        if self.stage_name in {"hair-appearance", "hair-surface"}:
            settings.update(hair_settings(self.inputs, surface=self.stage_name == "hair-surface"))
        else:
            settings.update(morphing_settings(self.inputs))
        return settings

    @property
    def command(self) -> list[str | Path]:
        return [
            PYTHON, "-m", "emma.algorithms.morphing.optimizer.backend",
            self.inputs.model_path / "routecore_recipe.json",
        ]


def _inputs(
    context: OptimizationContext,
    *,
    initial_checkpoint: Path,
    model_path: Path,
    base_route_dir: Path,
    override_route_dir: Path,
) -> OptimizerInputs:
    camera = context.recipe.camera
    source_scene = context.inputs.source_scene
    return OptimizerInputs(
        identity=context.plan.case.identity,
        source_scene=source_scene,
        source_checkpoint=context.inputs.checkpoint,
        initial_checkpoint=initial_checkpoint,
        model_path=model_path,
        template_obj=context.inputs.target_template,
        target_param=context.inputs.target_param,
        target_texture_obj=context.inputs.target_obj,
        front_gt=context.inputs.target_front,
        flame_motion_dir=context.inputs.flame_motion_source,
        front_camera_json=context.inputs.front_camera,
        front_motion_npz=context.inputs.neutral_motion,
        side_motion_npz=context.inputs.side_motion,
        distribution_prior_dir=context.inputs.distribution_prior_dir,
        camera_ids=camera.camera_ids,
        front_camera_ids=camera.front_camera_ids,
        canonical_front_indices=camera.canonical_front_indices,
        view_count=camera.view_count,
        motion_fields=camera.motion_fields,
        routes=resolve_route_paths(base_route_dir, override_route_dir),
    )


def warmup_stage(context: OptimizationContext) -> OptimizerStage:
    paths = context.paths
    return OptimizerStage(
        "warmup", _inputs(context, initial_checkpoint=paths.preblend_checkpoint,
                          model_path=paths.warmup_model, base_route_dir=paths.warmup_routes,
                          override_route_dir=paths.warmup_routes),
        context.recipe.warmup_iterations,
    )


def joint_stage(context: OptimizationContext) -> OptimizerStage:
    paths = context.paths
    return OptimizerStage(
        "joint", _inputs(context, initial_checkpoint=paths.birth_checkpoint,
                         model_path=paths.joint_model, base_route_dir=paths.joint_routes,
                         override_route_dir=paths.joint_routes),
        context.recipe.joint_iterations,
    )


def hair_appearance_stage(context: OptimizationContext) -> OptimizerStage:
    paths = context.paths
    return OptimizerStage(
        "hair-appearance", _inputs(context, initial_checkpoint=paths.sh0_checkpoint,
                                   model_path=paths.hair_appearance_model, base_route_dir=paths.joint_routes,
                                   override_route_dir=paths.hair_appearance_routes),
        context.recipe.hair_to_skin.appearance_iterations,
    )


def hair_surface_stage(context: OptimizationContext) -> OptimizerStage:
    paths = context.paths
    return OptimizerStage(
        "hair-surface", _inputs(context, initial_checkpoint=paths.hair_normal_checkpoint,
                                model_path=paths.hair_surface_model, base_route_dir=paths.joint_routes,
                                override_route_dir=paths.hair_surface_routes),
        context.recipe.hair_to_skin.surface_iterations,
    )
