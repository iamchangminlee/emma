"""Build the commands for each stage of Gaussian avatar optimization."""

from __future__ import annotations

from pathlib import Path

from emma.optimization.context import OptimizationContext
from emma.optimization.process import PYTHON


def preblend(context: OptimizationContext) -> list[str | Path]:
    recipe = context.recipe
    controls = context.paths.controls_dir
    return [
        PYTHON,
        "-m",
        "emma.algorithms.preblend",
        "--source-checkpoint",
        context.inputs.checkpoint,
        "--target-local",
        controls / "gaussian_splat_transport_target_local.npy",
        "--transport-mask",
        controls / "gaussian_splat_transport_mask.npy",
        "--src-pres-mask",
        context.inputs.route_dir / "gaussian_src_pres.npy",
        "--output-dir",
        context.paths.preblend_dir,
        "--blends",
        str(recipe.preblend),
        "--transport-floor",
        str(recipe.preblend_transport_floor),
        "--src-pres-max",
        str(recipe.preblend_src_pres_max),
        "--save-device",
        "cuda",
    ]


def scale_routes(context: OptimizationContext) -> list[str | Path]:
    camera = context.recipe.camera
    target_param: str | Path = (
        context.inputs.target_param
        if getattr(context.recipe, "target_mesh_refinement_enabled", True)
        else ""
    )
    return [
        PYTHON,
        "-m",
        "emma.algorithms.scale_routes",
        "--source-path",
        context.inputs.source_scene,
        "--checkpoint",
        context.paths.preblend_checkpoint,
        "--vhap-param",
        target_param,
        "--front-image",
        context.inputs.target_front,
        "--route-dir",
        context.inputs.route_dir,
        "--output-dir",
        context.paths.scale_dir,
        "--camera-ids",
        camera.camera_ids,
        "--front-id",
        str(camera.front_view_id),
        "--front-camera-json",
        context.inputs.front_camera,
        "--front-motion-npz",
        context.inputs.neutral_motion,
        "--front-motion-fields",
        camera.motion_fields,
        "--side-motion-npz",
        context.inputs.side_motion,
        "--side-motion-fields",
        camera.motion_fields,
    ]


def derive_identity_lineage(context: OptimizationContext) -> list[str | Path]:
    lineage = context.paths.topology_dir / "source_identity_indices.npy"
    manifest = context.paths.topology_dir / "source_identity_manifest.json"
    return [
        PYTHON,
        "-m",
        "emma.algorithms.topology_lineage",
        "--source-checkpoint",
        context.paths.preblend_checkpoint,
        "--checkpoint",
        context.paths.coverage_checkpoint,
        "--lineage",
        lineage,
        "--manifest",
        manifest,
        "--require-identity",
    ]


def materialize_warmup_routes(context: OptimizationContext) -> list[str | Path]:
    lineage = context.paths.topology_dir / "source_identity_indices.npy"
    return [
        PYTHON,
        "-m",
        "emma.algorithms.route_materializer",
        "materialize",
        "--stage",
        "source_identity",
        "--checkpoint",
        context.paths.coverage_checkpoint,
        "--lineage",
        lineage,
        "--root-lineage",
        lineage,
        "--output-dir",
        context.paths.warmup_routes,
        "--route-dir",
        context.inputs.route_dir,
        "--control-dir",
        context.paths.controls_dir,
        "--scale-dir",
        context.paths.scale_dir,
        "--base-env",
        context.paths.compatibility_map_env,
    ]


def validate_routes(context: OptimizationContext, checkpoint: Path, route_dir: Path) -> list[str | Path]:
    return [
        PYTHON,
        "-m",
        "emma.algorithms.route_materializer",
        "validate",
        "--checkpoint",
        checkpoint,
        "--route-dir",
        route_dir,
        "--skip-hash-report",
    ]


def select_parents(context: OptimizationContext) -> list[str | Path]:
    selector = context.recipe.selector
    camera = context.recipe.camera
    if selector.selection_mode != "persistent":
        raise ValueError(
            "native Full V11 parent selection supports only the approved "
            f"persistent mode, got {selector.selection_mode!r}"
        )
    return [
        PYTHON,
        "-m",
        "emma.algorithms.parent_selector",
        "--character",
        context.plan.case.style,
        "--checkpoint",
        context.paths.warmup_checkpoint,
        "--source-path",
        context.inputs.source_scene,
        "--vhap-param",
        context.inputs.target_param,
        "--front-image",
        context.inputs.target_front,
        "--textured-mesh-obj",
        context.inputs.target_obj,
        "--route-dir",
        context.paths.warmup_routes,
        "--output-dir",
        context.paths.selector_dir,
        "--camera-ids",
        camera.camera_ids,
        "--front-id",
        str(camera.front_view_id),
        "--front-camera-json",
        context.inputs.front_camera,
        "--front-motion-npz",
        context.inputs.neutral_motion,
        "--front-motion-fields",
        camera.motion_fields,
        "--side-motion-npz",
        context.inputs.side_motion,
        "--side-motion-fields",
        camera.motion_fields,
        "--ga-timestep",
        str(camera.ga_timestep),
        "--expected-view-count",
        str(camera.view_count),
        "--children-per-parent",
        str(selector.selector_children_per_parent),
        "--min-seen-views",
        str(selector.min_seen_views),
        "--min-hit-views",
        str(selector.min_hit_views),
        "--min-persistence",
        str(selector.min_persistence),
        "--min-mean-radius",
        str(selector.min_mean_radius),
        "--min-child-footprint-px",
        str(selector.min_child_footprint_px),
        "--min-mean-residual",
        str(selector.min_mean_residual),
        "--min-mean-detail-gap",
        str(selector.min_mean_detail_gap),
        "--min-persistent-signal-mass",
        str(selector.min_persistent_signal_mass),
        "--min-target-rgb-std",
        str(selector.min_target_rgb_std),
        "--min-responsibility-mass",
        str(selector.min_responsibility_mass),
        "--completion-min-seen-views",
        str(selector.completion_min_seen_views),
        "--completion-min-hit-views",
        str(selector.completion_min_hit_views),
        "--completion-min-mean-radius",
        str(selector.completion_min_mean_radius),
        "--completion-min-mean-residual",
        str(selector.completion_min_mean_residual),
        "--completion-min-mean-detail-gap",
        str(selector.completion_min_mean_detail_gap),
        "--completion-min-target-rgb-std",
        str(selector.completion_min_target_rgb_std),
        "--tail-min-views",
        str(selector.tail_min_views),
        "--tail-min-signal-mass",
        str(selector.tail_min_signal_mass),
        "--tail-min-view-signal-mass",
        str(selector.tail_min_view_signal_mass),
        "--tail-min-mean-radius",
        str(selector.tail_min_mean_radius),
        "--tail-min-target-rgb-std",
        str(selector.tail_min_target_rgb_std),
        "--selection-layers",
        str(selector.selection_layers),
        "--safety-max-parents",
        str(selector.audit_max_parents),
        "--parent-overflow-policy",
        selector.overflow_policy,
    ]


def birth_variable_children(context: OptimizationContext) -> list[str | Path]:
    child = context.recipe.variable_children
    camera = context.recipe.camera
    return [
        PYTHON,
        "-m",
        "emma.algorithms.child_birth",
        "--checkpoint",
        context.paths.warmup_checkpoint,
        "--source-path",
        context.inputs.source_scene,
        "--vhap-param",
        context.inputs.target_param,
        "--front-image",
        context.inputs.target_front,
        "--textured-mesh-obj",
        context.inputs.target_obj,
        "--selected-parents",
        context.paths.selector_parents,
        "--contributor-metrics",
        context.paths.selector_metrics,
        "--deformation-route",
        context.inputs.route_distribution_dir / "gaussian_mesh_geometry.npy",
        "--warmup-root-lineage",
        context.paths.warmup_routes / "route_root_parent_indices.npy",
        "--output-dir",
        context.paths.birth_dir,
        "--save-checkpoint",
        context.paths.birth_checkpoint,
        "--camera-ids",
        camera.camera_ids,
        "--front-id",
        str(camera.front_view_id),
        "--front-camera-json",
        context.inputs.front_camera,
        "--front-motion-npz",
        context.inputs.neutral_motion,
        "--front-motion-fields",
        camera.motion_fields,
        "--side-motion-npz",
        context.inputs.side_motion,
        "--side-motion-fields",
        camera.motion_fields,
        "--checkpoint-iteration",
        str(child.checkpoint_iteration),
        "--deformation-4",
        str(child.deformation_4),
        "--deformation-16",
        str(child.deformation_16),
        "--deformation-64",
        str(child.deformation_64),
        "--capacity-need-4",
        str(child.capacity_need_4),
        "--capacity-need-16",
        str(child.capacity_need_16),
        "--capacity-need-64",
        str(child.capacity_need_64),
        "--capacity-floor",
        str(child.capacity_floor),
        "--mesh-fg-threshold",
        str(child.mesh_fg_threshold),
        "--current-alpha-threshold",
        str(child.current_alpha_threshold),
        "--boundary-margin",
        str(child.boundary_margin),
        "--min-layer-weight",
        str(child.min_layer_weight),
        "--ga-timestep",
        str(camera.ga_timestep),
        "--skip-diagnostic-io",
    ]


def materialize_joint_routes(context: OptimizationContext) -> list[str | Path]:
    return [
        PYTHON,
        "-m",
        "emma.algorithms.route_materializer",
        "materialize",
        "--stage",
        "variable_children_v11",
        "--checkpoint",
        context.paths.birth_checkpoint,
        "--lineage",
        context.paths.birth_parent_lineage,
        "--root-lineage",
        context.paths.birth_root_lineage,
        "--lineage-slot",
        context.paths.birth_lineage_slot,
        "--output-dir",
        context.paths.joint_routes,
        "--source-override-dir",
        context.paths.warmup_routes,
        "--source-route-manifest",
        context.paths.warmup_routes / "route_lineage_manifest.json",
        "--appended-route-mode",
        "editable-defaults",
        "--base-env",
        context.paths.compatibility_map_env,
    ]


def finish_sh0(context: OptimizationContext) -> list[str | Path]:
    camera = context.recipe.camera
    target_param: str | Path = (
        context.inputs.target_param
        if getattr(context.recipe, "target_mesh_refinement_enabled", True)
        else ""
    )
    command: list[str | Path] = [
        PYTHON,
        "-m",
        "emma.algorithms.sh0_finish",
        "--character",
        context.plan.case.style,
        "--checkpoint",
        context.paths.joint_checkpoint,
        "--source-path",
        context.inputs.source_scene,
        "--vhap-param",
        target_param,
        "--front-image",
        context.inputs.target_front,
        "--textured-mesh-obj",
        context.inputs.target_obj,
        "--route-dir",
        context.paths.joint_routes,
        "--camera-ids",
        camera.camera_ids,
        "--front-id",
        str(camera.front_view_id),
        "--front-camera-json",
        context.inputs.front_camera,
        "--front-motion-npz",
        context.inputs.neutral_motion,
        "--front-motion-fields",
        camera.motion_fields,
        "--side-motion-npz",
        context.inputs.side_motion,
        "--side-motion-fields",
        camera.motion_fields,
        "--output-dir",
        context.paths.sh0_dir,
        "--expected-view-count",
        str(camera.view_count),
        "--epochs",
        str(context.recipe.sh0_epochs),
        "--feature-lr",
        str(context.recipe.sh0_feature_lr),
        "--src-pres-hard-threshold",
        "0.5",
        "--save-checkpoint",
        context.paths.sh0_checkpoint,
        "--checkpoint-iteration",
        str(context.recipe.sh0_checkpoint_iteration),
        "--run-label",
        "Targeted tgt_app SH0 finish",
    ]
    if not context.recipe.gradient_modulation_enabled:
        command.append("--disable-gradient-modulation")
    return command


def build_hair_routes(context: OptimizationContext) -> list[str | Path]:
    recipe = context.recipe.hair_to_skin
    return [
        PYTHON,
        "-m",
        "emma.algorithms.hair_routes",
        "--checkpoint",
        context.paths.sh0_checkpoint,
        "--route-dir",
        context.paths.joint_routes,
        "--parent-indices",
        context.paths.birth_parents,
        "--output-dir",
        context.paths.hair_dir,
        "--children-per-parent",
        str(recipe.inherited_children_per_parent),
        "--minimum-family-count",
        str(recipe.minimum_family_count),
    ]


def hair_normal_snap(context: OptimizationContext) -> list[str | Path]:
    return [
        PYTHON,
        "-m",
        "emma.algorithms.hair_normal_snap",
        "--checkpoint",
        context.paths.hair_appearance_checkpoint,
        "--family-mask",
        context.paths.hair_family_mask,
        "--output-checkpoint",
        context.paths.hair_normal_checkpoint,
        "--summary",
        context.paths.hair_dir / "normal_snap_summary.json",
        "--normal-axis",
        "1",
        "--normal-value",
        "0",
        "--max-abs-normal-distance",
        str(context.recipe.hair_to_skin.normal_snap_max_abs_distance),
    ]


def finish_first_surface(
    context: OptimizationContext,
    *,
    source_checkpoint: Path,
    source_tag: str,
    source_iteration: int,
) -> list[str | Path]:
    recipe = context.recipe.first_surface
    camera = context.recipe.camera
    target_param: str | Path = (
        context.inputs.target_param
        if getattr(context.recipe, "target_mesh_refinement_enabled", True)
        else ""
    )
    command: list[str | Path] = [
        PYTHON,
        "-m",
        "emma.algorithms.first_surface",
        "--character",
        context.plan.case.style,
        "--checkpoint",
        source_checkpoint,
        "--source-path",
        context.inputs.source_scene,
        "--vhap-param",
        target_param,
        "--front-image",
        context.inputs.target_front,
        "--front-reliable-protect-mask",
        context.inputs.front_reliable_protect_mask,
        "--textured-mesh-obj",
        context.inputs.target_obj,
        "--output-dir",
        context.paths.first_surface_dir,
        "--color-checkpoint",
        context.paths.first_surface_color_checkpoint,
        "--joint-checkpoint",
        context.paths.final_checkpoint,
        "--camera-ids",
        camera.camera_ids,
        "--front-id",
        str(camera.front_view_id),
        "--front-camera-json",
        context.inputs.front_camera,
        "--front-motion-npz",
        context.inputs.neutral_motion,
        "--front-motion-fields",
        camera.motion_fields,
        "--side-motion-npz",
        context.inputs.side_motion,
        "--side-motion-fields",
        camera.motion_fields,
        "--ga-timestep",
        str(camera.ga_timestep),
        "--expected-source-iteration",
        str(source_iteration),
        "--required-source-run-tag",
        source_tag,
        "--phase-a-epochs",
        str(recipe.phase_a_epochs),
        "--phase-b-epochs",
        str(recipe.phase_b_epochs),
        "--phase-a-sh0-lr",
        str(recipe.phase_a_sh0_lr),
        "--phase-b-sh0-lr",
        str(recipe.phase_b_sh0_lr),
        "--phase-b-opacity-lr",
        str(recipe.phase_b_opacity_lr),
        "--rgb-weight",
        str(recipe.rgb_weight),
        "--coverage-weight",
        str(recipe.coverage_weight),
        "--alpha-floor",
        str(recipe.alpha_floor),
        "--min-deficit",
        str(recipe.min_deficit),
        "--surface-depth-band",
        str(recipe.surface_depth_band),
        "--max-local-depth-range",
        str(recipe.max_local_depth_range),
        "--mesh-fg-threshold",
        str(recipe.mesh_fg_threshold),
        "--boundary-margin",
        str(recipe.boundary_margin),
        "--front-reliable-threshold",
        str(recipe.front_reliable_threshold),
        "--mass-epsilon",
        str(recipe.mass_epsilon),
        "--max-mass-conservation-relative-error",
        str(recipe.max_mass_conservation_relative_error),
        "--max-opacity",
        str(recipe.max_opacity),
    ]
    if not context.recipe.gradient_modulation_enabled:
        command.append("--disable-gradient-modulation")
    return command
