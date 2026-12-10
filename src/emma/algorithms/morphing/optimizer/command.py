"""Build the exact Full V11 GA optimizer command without the legacy launcher."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from emma.algorithms.morphing.optimizer.options import (
    RouteCoreInputs,
    RouteCoreOptions,
    resolve_route_paths,
    validate_inputs,
)
from emma.optimization.context import OptimizationContext
from emma.optimization.process import GA_ROOT, PYTHON
from emma.runtime.scientific_smoke import SCIENTIFIC_RUNTIME


def _append(command: list[str | Path], flag: str, value: object) -> None:
    command.extend((flag, str(value)))


def build_optimizer_command(
    inputs: RouteCoreInputs, options: RouteCoreOptions
) -> list[str | Path]:
    """Return the historical GA argv for one typed Full V11 stage."""

    validate_inputs(inputs, options)
    routes = inputs.routes
    interval = options.iterations
    animation_dir = (
        SCIENTIFIC_RUNTIME / "assets" / "animation" / f"{inputs.identity}_EMO1_dummy"
    )
    command: list[str | Path] = [
        PYTHON,
        GA_ROOT / "optimize_character.py",
        "--source_path",
        inputs.source_scene,
        "--model_path",
        inputs.model_path,
        "--checkpoint",
        inputs.initial_checkpoint,
        "--white_background",
        "--eval",
        "--bind_to_mesh",
        "--different_data",
        "--quiet",
        "--vhap_template_mesh",
        inputs.template_obj,
        "--vhap_canonical_flame_param",
        inputs.target_param,
        "--vhap_template_zero_shape_static",
        "--vhap_template_zero_motion",
        "--flame_motion_source_dir",
        inputs.flame_motion_dir,
        "--flame_motion_fields",
        inputs.motion_fields,
        "--mv_camera_source",
        "ga_scene",
        "--ga_mv_camera_ids",
        inputs.camera_ids,
        "--ga_mv_front_camera_ids",
        inputs.front_camera_ids,
        "--ga_mv_front_gt_path",
        inputs.front_gt,
        "--ga_mv_extra_front_camera_json",
        inputs.front_camera_json,
        "--ga_mv_front_motion_npz",
        inputs.front_motion_npz,
        "--ga_mv_front_motion_fields",
        inputs.motion_fields,
        "--ga_mv_side_motion_npz",
        inputs.side_motion_npz,
        "--ga_mv_side_motion_fields",
        inputs.motion_fields,
        "--max_views",
        str(inputs.view_count),
        "--view_batch_size",
        str(inputs.view_count),
        "--vis_num_views",
        str(inputs.view_count),
        "--use_mv_global_pose",
        "--soap_animation_dir",
        animation_dir,
        "--skip_animation",
        "--soap_iterations",
        str(options.iterations),
        "--save_interval",
        str(interval),
        "--vis_interval",
        str(interval),
        "--debug_render_mesh_strip",
        "--fix_gs_number",
        "--freeze_gs_sh_rest",
        "--force_active_sh_degree",
        "0",
        "--disable_sh_degree_increment",
        "--use_canonical_mvc",
        "--canonical_mvc_start_iter",
        "1",
        "--canonical_mvc_front_indices",
        inputs.canonical_front_indices,
        "--canonical_mvc_front_photo_weight",
        "3.4",
        "--canonical_mvc_front_focus_weight",
        "4.0",
        "--canonical_mvc_front_focus_gap_boost",
        "2.0",
        "--canonical_mvc_sil_weight",
        "0.0",
        "--canonical_mvc_depth_weight",
        "0.0",
        "--canonical_mvc_normal_weight",
        "0.0",
        "--canonical_mvc_rgb_weight",
        "0.0",
        "--canonical_mvc_side_photo_weight",
        "0.0",
        "--canonical_mvc_textured_mesh_obj",
        inputs.target_texture_obj,
        "--canonical_mvc_textured_mesh_camera_mode",
        "current",
        "--canonical_mvc_mesh_alpha_source",
        "textured",
    ]
    fixed_values = (
        ("--canonical_mvc_mesh_sil_weight", options.mesh_sil_weight),
        ("--canonical_mvc_mesh_sil_mask_floor", "1.0"),
        ("--canonical_mvc_mesh_edge_weight", "0.12"),
        ("--canonical_mvc_mesh_outside_weight", options.mesh_outside_weight),
        ("--canonical_mvc_mesh_outside_band_dilate", "0"),
        ("--canonical_mvc_mesh_outside_band_floor", "0.0"),
        ("--canonical_mvc_mesh_outside_power", "1.0"),
        ("--canonical_mvc_mesh_outside_alpha_power", "1.0"),
        ("--canonical_mvc_mesh_outside_smooth", "0"),
        ("--canonical_mvc_mesh_outside_mask_floor", "0.0"),
        ("--runtime_mesh_outside_opacity_weight", options.runtime_mesh_outside_opacity_weight),
        ("--runtime_mesh_outside_ratio_floor", options.runtime_mesh_outside_ratio_floor),
        ("--runtime_mesh_outside_mass_floor", options.runtime_mesh_outside_mass_floor),
        ("--runtime_mesh_outside_opacity_cap", options.runtime_mesh_outside_opacity_cap),
        ("--runtime_mesh_outside_hard_cap_interval", options.runtime_mesh_outside_hard_cap_interval),
        ("--runtime_mesh_outside_hard_cap_src_pres_max", options.runtime_mesh_outside_hard_cap_src_pres_max),
        ("--runtime_mesh_outside_hard_cap_geo_max", options.runtime_mesh_outside_hard_cap_geo_max),
        ("--runtime_mesh_outside_geometry_interval", options.runtime_mesh_outside_geometry_interval),
        ("--runtime_mesh_outside_geometry_ratio_floor", options.runtime_mesh_outside_geometry_ratio_floor),
        ("--runtime_mesh_outside_geometry_xyz_ratio_floor", options.runtime_mesh_outside_geometry_xyz_ratio_floor),
        ("--runtime_mesh_outside_geometry_xyz_blend", options.runtime_mesh_outside_geometry_xyz_blend),
        ("--runtime_mesh_outside_geometry_scale_decay", options.runtime_mesh_outside_geometry_scale_decay),
        ("--runtime_mesh_outside_geometry_src_pres_max", options.runtime_mesh_outside_geometry_src_pres_max),
        ("--runtime_mesh_outside_geometry_fallback_scale_max", options.runtime_mesh_outside_geometry_fallback_scale_max),
        ("--runtime_mesh_outside_geometry_fallback_ratio_floor", options.runtime_mesh_outside_geometry_fallback_ratio_floor),
        ("--runtime_mesh_outside_geometry_fallback_force_ratio_floor", options.runtime_mesh_outside_geometry_fallback_force_ratio_floor),
        ("--runtime_mesh_outside_geometry_fallback_src_pres_max", options.runtime_mesh_outside_geometry_fallback_src_pres_max),
        ("--runtime_mesh_outside_geometry_fallback_start_iter", options.runtime_mesh_outside_geometry_fallback_start_iter),
        ("--runtime_mesh_outside_geometry_fallback_opacity_cap", options.runtime_mesh_outside_geometry_fallback_opacity_cap),
        ("--runtime_mesh_disconnected_alpha_threshold", options.runtime_mesh_disconnected_alpha_threshold),
        ("--runtime_mesh_disconnected_src_pres_max", options.runtime_mesh_disconnected_src_pres_max),
        ("--canonical_mvc_mesh_rgb_weight", options.mesh_rgb_weight),
        ("--canonical_mvc_mesh_rgb_ssim_weight", options.mesh_rgb_ssim_weight),
        ("--canonical_mvc_mesh_rgb_gradient_weight", options.mesh_rgb_gradient_weight),
        ("--canonical_mvc_mesh_rgb_spurious_gradient_weight", options.mesh_rgb_spurious_gradient_weight),
        ("--canonical_mvc_mesh_rgb_spurious_gradient_margin", options.mesh_rgb_spurious_gradient_margin),
        ("--canonical_mvc_mesh_rgb_lowpass_kernel", options.mesh_rgb_lowpass),
        ("--gaussian_route_src_pres_path", routes["src_pres"]),
        ("--gaussian_route_geo_edit_path", routes["geo_edit"]),
        ("--gaussian_route_app_edit_path", routes["app_edit"]),
        ("--gaussian_route_opacity_edit_path", routes["opacity_edit"]),
        ("--gaussian_route_scale_expand_path", routes["scale_expand"]),
        ("--gaussian_route_scale_shrink_path", routes["scale_shrink"]),
        ("--gaussian_route_src_pres_hard_threshold", "0.5"),
        ("--gaussian_route_geo_floor", options.route_geo_floor),
        ("--gaussian_route_app_floor", options.route_app_floor),
        ("--gaussian_route_opacity_floor", options.route_opacity_floor),
        ("--gaussian_route_grad_log_interval", options.log_interval),
        ("--canonical_mvc_log_interval", options.log_interval),
        ("--canonical_mvc_src_pres_gaussian_mask_path", routes["src_pres"]),
        ("--canonical_mvc_source_alpha_floor_weight", options.source_alpha_floor_weight),
        ("--canonical_mvc_source_alpha_floor", "0.96"),
        ("--canonical_mvc_source_alpha_floor_threshold", "0.04"),
        ("--canonical_mvc_source_alpha_floor_softness", "0.12"),
        ("--canonical_mvc_source_alpha_reference_checkpoint", inputs.source_checkpoint),
        ("--canonical_mvc_source_alpha_preserve_gaussian_mask_path", routes["source_alpha_preserve"]),
        ("--canonical_mvc_source_alpha_preserve_floor", "0.0"),
    )
    for flag, value in fixed_values:
        _append(command, flag, value)

    command.append("--use_per_gaussian_route_gradients")
    if options.cache_pose_states:
        command.append("--cache_mv_pose_mesh_states")
    if options.cache_targets_gpu:
        command.append("--canonical_mvc_cache_targets_on_gpu")
    for enabled, flag in (
        (options.skip_unused_render_outputs, "--fast-skip-unused-render-outputs"),
        (options.preserve_pose_cache_restore, "--fast-preserve-pose-cache-restore"),
        (options.defer_monitor_stats, "--fast-defer-monitor-stats"),
        (options.skip_zero_weight_preparation, "--fast-skip-zero-weight-prep"),
        (options.skip_diagnostics, "--fast-skip-routecore-diagnostics"),
        (options.runtime_mesh_disconnected_only, "--runtime_mesh_disconnected_only"),
        (options.mesh_rgb_features_only, "--canonical_mvc_mesh_rgb_features_only"),
    ):
        if enabled:
            command.append(flag)
    if options.mesh_rgb_mask != "none":
        mask = routes["tgt_app"] if options.mesh_rgb_mask == "route" else options.mesh_rgb_mask
        _append(command, "--canonical_mvc_mesh_rgb_gaussian_mask_path", mask)
    _append(
        command,
        "--canonical_mvc_mesh_rgb_gaussian_mask_pad_value",
        options.mesh_rgb_mask_pad_value,
    )

    if options.distribution_mode != "none":
        prior = inputs.distribution_prior_dir
        distribution_values = (
            ("--human_distribution_prior_dir", prior),
            ("--human_distribution_geo_edit_map_path", routes["geo_edit"]),
            ("--human_distribution_app_edit_map_path", routes["app_edit"]),
            ("--human_distribution_opacity_edit_map_path", routes["opacity_edit"]),
            ("--human_distribution_opacity_edit_suppress", "1.0"),
            ("--human_distribution_scale_geo_suppress", "0.0"),
            ("--human_distribution_moment_edit_suppress", "1.0"),
            ("--human_distribution_support_neighbor_weight", "0.0"),
            ("--human_distribution_prior_weight_floor", "0.0"),
            ("--human_distribution_opacity_floor_weight", "0.04"),
            ("--human_distribution_opacity_floor_ratio", "0.90"),
            ("--human_distribution_opacity_floor_margin", "0.015"),
            ("--human_distribution_opacity_source_threshold", "0.15"),
            ("--human_distribution_opacity_moment_weight", "0.01"),
            ("--human_distribution_scale_cap_weight", "0.05"),
            ("--human_distribution_scale_cap_ratio", "1.20"),
            ("--human_distribution_scale_cap_margin", "0.015"),
            ("--human_distribution_scale_axis_cap_weight", "0.08"),
            ("--human_distribution_scale_axis_cap_ratio", "1.35"),
            ("--human_distribution_scale_axis_cap_margin", "0.020"),
            ("--human_distribution_scale_moment_weight", "0.01"),
            ("--human_distribution_bright_low_op_weight", "0.0"),
            ("--human_distribution_gray_low_op_weight", "0.0"),
            ("--human_distribution_risk_moment_weight", "0.0"),
            ("--human_distribution_log_interval", "100"),
        )
        command.append("--use_human_distribution_prior")
        for flag, value in distribution_values:
            _append(command, flag, value)
        if options.distribution_mode in {"full", "full_local"}:
            for flag, value in (
                ("--human_distribution_color_dev_weight", "0.012"),
                ("--human_distribution_color_dev_ratio", "1.20"),
                ("--human_distribution_color_dev_margin", "0.050"),
                ("--human_distribution_residual_moment_weight", "0.010"),
            ):
                _append(command, flag, value)
        else:
            _append(command, "--human_distribution_color_dev_weight", "0.0")
            _append(command, "--human_distribution_residual_moment_weight", "0.0")
        if options.distribution_mode == "full_local":
            _append(command, "--human_distribution_xyz_residual_weight", options.xyz_residual_weight)
            _append(command, "--human_distribution_xyz_residual_margin", options.xyz_residual_margin)
        else:
            _append(command, "--human_distribution_xyz_residual_weight", "0.0")

    if options.kinematic_mode == "route_trust":
        preserve = inputs.distribution_prior_dir / "source_distribution_weight.npy"
        if not preserve.is_file() or preserve.is_symlink():
            raise FileNotFoundError(f"missing source distribution weight: {preserve}")
        command.append("--use_source_anchor")
        for flag, value in (
            ("--source_anchor_lambda_xyz", "0.020"),
            ("--source_anchor_lambda_scale", "0.0"),
            ("--source_anchor_lambda_rotation", "0.008"),
            ("--source_anchor_lambda_opacity", "0.0"),
            ("--source_anchor_lambda_features", "0.0"),
            ("--source_anchor_xyz_threshold", "0.20"),
            ("--source_anchor_rotation_threshold", "0.15"),
            ("--source_anchor_edit_signal", "edit_map"),
            ("--source_anchor_edit_floor", "0.10"),
            ("--source_anchor_edit_ceil", "0.80"),
            ("--source_anchor_edit_power", "1.0"),
            ("--source_anchor_min_preserve", "0.03"),
            ("--source_anchor_geo_min_preserve", "0.03"),
            ("--source_anchor_preserve_map_path", preserve),
            ("--source_anchor_preserve_mask_floor", "0.0"),
            ("--source_anchor_geo_edit_map_path", routes["geo_edit"]),
            ("--source_anchor_app_edit_map_path", routes["app_edit"]),
            ("--source_anchor_opacity_edit_map_path", routes["opacity_edit"]),
        ):
            _append(command, flag, value)

    for flag, value in (
        ("--feature_lr", options.feature_lr),
        ("--opacity_lr", options.opacity_lr),
        ("--scaling_lr", options.scaling_lr),
        ("--rotation_lr", options.rotation_lr),
    ):
        if value >= 0.0:
            _append(command, flag, value)
    if options.freeze_spatial:
        command.append("--freeze_gs_spatial")
    if options.freeze_xyz:
        command.append("--freeze_gs_xyz")
    if options.opacity_mode == "frozen":
        command.append("--freeze_gs_opacity")
    if options.scale_mode == "frozen":
        command.append("--freeze_gs_scaling")
    return command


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


class RouteCoreProcessError(RuntimeError):
    """Raised when a command is not the frozen GA RouteCore executable."""


def process_command(optimizer_argv: Sequence[str | Path]) -> list[str]:
    """Keep the optimizer in the interpreter seeded by run_command."""
    command = list(map(str, optimizer_argv))
    if len(command) < 3:
        raise RouteCoreProcessError("incomplete GA optimizer command")
    if Path(command[0]) != PYTHON:
        raise RouteCoreProcessError("RouteCore must use the frozen Python")
    if Path(command[1]) != GA_ROOT / "optimize_character.py":
        raise RouteCoreProcessError("RouteCore must use the frozen GA optimizer")
    if "--skip_animation" not in command:
        raise RouteCoreProcessError("RouteCore must not use animation supervision")
    return [
        command[0],
        "-m",
        "emma.algorithms.morphing.optimizer.backend",
        "--optimizer-script",
        command[1],
        "--",
        *command[2:],
    ]
