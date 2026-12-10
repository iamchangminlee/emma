"""Approved Full V11 RouteCore stage definitions.

Each factory maps the frozen EMMS recipe to one explicit GA optimizer command
configuration.  There is no general experiment parser and no ambient default.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from emma.algorithms.routecore_command import build_optimizer_command
from emma.algorithms.routecore_contract import (
    RouteCoreInputs,
    RouteCoreOptions,
    resolve_route_paths,
)
from emma.optimization.context import OptimizationContext


@dataclass(frozen=True)
class RouteCoreStage:
    stage_name: str
    inputs: RouteCoreInputs
    options: RouteCoreOptions

    @property
    def command(self) -> list[str | Path]:
        return build_optimizer_command(self.inputs, self.options)


def _inputs(
    context: OptimizationContext,
    *,
    initial_checkpoint: Path,
    model_path: Path,
    base_route_dir: Path,
    override_route_dir: Path,
) -> RouteCoreInputs:
    camera = context.recipe.camera
    source_scene = context.inputs.source_scene
    return RouteCoreInputs(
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
        retain_source_supporting_mesh=(
            not context.recipe.target_mesh_refinement_enabled
        ),
    )


def _full_options(context: OptimizationContext, *, iterations: int) -> RouteCoreOptions:
    recipe = context.recipe.routecore
    fast = context.recipe.fast
    return RouteCoreOptions(
        iterations=iterations,
        mesh_rgb_weight=recipe.mesh_rgb_weight,
        mesh_rgb_ssim_weight=recipe.mesh_rgb_ssim_weight,
        mesh_rgb_gradient_weight=recipe.mesh_rgb_gradient_weight,
        mesh_rgb_spurious_gradient_weight=recipe.mesh_rgb_spurious_gradient_weight,
        mesh_rgb_spurious_gradient_margin=recipe.mesh_rgb_spurious_gradient_margin,
        mesh_rgb_lowpass=recipe.mesh_rgb_lowpass,
        mesh_rgb_mask="route",
        mesh_rgb_mask_pad_value=recipe.mesh_rgb_gaussian_mask_pad_value,
        mesh_rgb_features_only=recipe.mesh_rgb_features_only,
        runtime_mesh_outside_opacity_weight=recipe.runtime_mesh_outside_opacity_weight,
        runtime_mesh_outside_hard_cap_interval=recipe.runtime_mesh_outside_hard_cap_interval,
        runtime_mesh_outside_geometry_interval=recipe.runtime_mesh_outside_geometry_interval,
        runtime_mesh_outside_geometry_xyz_blend=recipe.runtime_mesh_outside_geometry_xyz_blend,
        runtime_mesh_outside_geometry_scale_decay=recipe.runtime_mesh_outside_geometry_scale_decay,
        runtime_mesh_outside_geometry_fallback_start_iter=(
            recipe.runtime_mesh_outside_geometry_fallback_start_iter
        ),
        runtime_mesh_outside_geometry_fallback_opacity_cap=(
            recipe.runtime_mesh_outside_geometry_fallback_opacity_cap
        ),
        runtime_mesh_disconnected_alpha_threshold=(
            recipe.runtime_mesh_disconnected_alpha_threshold
        ),
        runtime_mesh_disconnected_src_pres_max=(
            recipe.runtime_mesh_disconnected_src_pres_max
        ),
        runtime_mesh_disconnected_only=recipe.runtime_mesh_disconnected_only,
        distribution_mode=recipe.distribution_mode,
        kinematic_mode=recipe.kinematic_mode,
        xyz_residual_weight=recipe.xyz_residual_weight,
        xyz_residual_margin=recipe.xyz_residual_margin,
        opacity_mode=recipe.opacity_mode,
        scale_mode=recipe.scale_mode,
        gradient_modulation=context.recipe.gradient_modulation_enabled,
        cache_pose_states=fast.cache_mv_pose_mesh_states,
        cache_targets_gpu=fast.cache_canonical_targets_gpu,
        skip_unused_render_outputs=fast.skip_unused_render_outputs,
        preserve_pose_cache_restore=fast.preserve_pose_cache_restore,
        defer_monitor_stats=fast.defer_monitor_stats,
        skip_zero_weight_preparation=fast.skip_zero_weight_preparation,
        skip_diagnostics=fast.skip_routecore_diagnostics,
    )


def warmup_stage(context: OptimizationContext) -> RouteCoreStage:
    return RouteCoreStage(
        stage_name="warmup",
        inputs=_inputs(
            context,
            initial_checkpoint=context.paths.coverage_checkpoint,
            model_path=context.paths.warmup_model,
            base_route_dir=context.paths.warmup_routes,
            override_route_dir=context.paths.warmup_routes,
        ),
        options=_full_options(context, iterations=context.recipe.warmup_iterations),
    )


def joint_stage(context: OptimizationContext) -> RouteCoreStage:
    return RouteCoreStage(
        stage_name="joint",
        inputs=_inputs(
            context,
            initial_checkpoint=context.paths.birth_checkpoint,
            model_path=context.paths.joint_model,
            base_route_dir=context.paths.joint_routes,
            override_route_dir=context.paths.joint_routes,
        ),
        options=_full_options(context, iterations=context.recipe.joint_iterations),
    )


def _hair_options(context: OptimizationContext, *, surface: bool) -> RouteCoreOptions:
    recipe = context.recipe.hair_to_skin
    fast = context.recipe.fast
    route_dir = context.paths.hair_surface_routes if surface else context.paths.hair_appearance_routes
    return RouteCoreOptions(
        iterations=recipe.surface_iterations if surface else recipe.appearance_iterations,
        log_interval=25,
        route_geo_floor=0.0,
        route_app_floor=0.0,
        route_opacity_floor=0.0,
        source_alpha_floor_weight=0.0,
        mesh_rgb_weight=1.0,
        mesh_rgb_ssim_weight=0.0,
        mesh_rgb_gradient_weight=0.2,
        mesh_rgb_spurious_gradient_weight=0.0,
        mesh_rgb_spurious_gradient_margin=0.01,
        mesh_rgb_lowpass=1,
        mesh_rgb_mask="none" if surface else route_dir / "gaussian_app_edit.npy",
        mesh_rgb_mask_pad_value=1.0 if surface else 0.0,
        mesh_rgb_features_only=False,
        runtime_mesh_outside_geometry_interval=0,
        runtime_mesh_outside_geometry_fallback_start_iter=0,
        runtime_mesh_outside_geometry_fallback_opacity_cap=0.03,
        runtime_mesh_disconnected_alpha_threshold=0.0,
        runtime_mesh_disconnected_src_pres_max=-1.0,
        runtime_mesh_disconnected_only=False,
        distribution_mode="none",
        kinematic_mode="none",
        opacity_mode="current",
        scale_mode="current",
        feature_lr=recipe.surface_feature_lr if surface else recipe.appearance_feature_lr,
        opacity_lr=recipe.surface_opacity_lr if surface else recipe.appearance_opacity_lr,
        scaling_lr=recipe.surface_scaling_lr if surface else -1.0,
        rotation_lr=recipe.surface_rotation_lr if surface else -1.0,
        freeze_spatial=not surface,
        freeze_xyz=surface,
        gradient_modulation=context.recipe.gradient_modulation_enabled,
        cache_pose_states=fast.cache_mv_pose_mesh_states,
        cache_targets_gpu=fast.cache_canonical_targets_gpu,
        skip_unused_render_outputs=fast.skip_unused_render_outputs,
        preserve_pose_cache_restore=fast.preserve_pose_cache_restore,
        defer_monitor_stats=fast.defer_monitor_stats,
        skip_zero_weight_preparation=fast.skip_zero_weight_preparation,
        skip_diagnostics=fast.skip_routecore_diagnostics,
    )


def hair_appearance_stage(context: OptimizationContext) -> RouteCoreStage:
    return RouteCoreStage(
        stage_name="hair-appearance",
        inputs=_inputs(
            context,
            initial_checkpoint=context.paths.sh0_checkpoint,
            model_path=context.paths.hair_appearance_model,
            base_route_dir=context.paths.joint_routes,
            override_route_dir=context.paths.hair_appearance_routes,
        ),
        options=_hair_options(context, surface=False),
    )


def hair_surface_stage(context: OptimizationContext) -> RouteCoreStage:
    return RouteCoreStage(
        stage_name="hair-surface",
        inputs=_inputs(
            context,
            initial_checkpoint=context.paths.hair_normal_checkpoint,
            model_path=context.paths.hair_surface_model,
            base_route_dir=context.paths.joint_routes,
            override_route_dir=context.paths.hair_surface_routes,
        ),
        options=_hair_options(context, surface=True),
    )


__all__ = [
    "RouteCoreStage",
    "hair_appearance_stage",
    "hair_surface_stage",
    "joint_stage",
    "warmup_stage",
]
