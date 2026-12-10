"""Build the isolated process environment for one optimization case."""

from __future__ import annotations

from emma.optimization.context import OptimizationContext
from emma.optimization.process import build_environment as _default_environment_builder
from emma.optimization.recipes import execution_cache_run_id


def build_optimization_environment(
    context: OptimizationContext,
    *,
    run_id: str,
    gpu: int,
    _environment_builder=_default_environment_builder,
) -> dict[str, str]:
    """Translate a frozen recipe and case into explicit process bindings."""

    camera = context.recipe.camera
    inputs = context.inputs
    paths = context.paths
    runtime_ablation = (
        context.recipe.ablation
        if context.recipe.adaptive_subdivision_enabled
        else "full"
    )
    bindings = {
        "EMMS_RANDOM_SEED": str(context.recipe.random_seed),
        "PYTHONHASHSEED": str(context.recipe.random_seed),
        "GSEDIT_HUMAN_CKPT": inputs.checkpoint,
        "GSEDIT_SOURCE_PATH": inputs.source_scene,
        "GSEDIT_FLAME_MOTION_SOURCE_DIR": inputs.flame_motion_source,
        "GSEDIT_TEXTURE_OBJ": inputs.target_obj,
        "GSEDIT_TEMPLATE_OBJ": inputs.target_template,
        "GSEDIT_FRONT_GT": inputs.target_front,
        "GSEDIT_VHAP_CANONICAL_FLAME_PARAM": inputs.target_param,
        "AVATAR_VHAP_PARAM": (
            inputs.target_param if context.recipe.target_mesh_refinement_enabled else ""
        ),
        "FRONT_RELIABLE_PROTECT_MASK": inputs.front_reliable_protect_mask,
        "GSEDIT_MAP_ROOT": context.plan.map_root,
        "GSEDIT_ROUTE_DIR": inputs.route_dir,
        "GSEDIT_BASE_ROUTE_DIR": inputs.route_dir,
        "GSEDIT_ROUTE_DISTRIBUTION_DIR": inputs.route_distribution_dir,
        "GSEDIT_HUMAN_DISTRIBUTION_PRIOR_DIR": inputs.distribution_prior_dir,
        "GSEDIT_OPTIMIZER_ROUTE_CONTROL_DIR": paths.controls_dir,
        "GSEDIT_SCALE_ROUTE_DIR": paths.scale_dir,
        "GSEDIT_MV_CAMERA_IDS": camera.camera_ids,
        "GSEDIT_MV_FRONT_CAMERA_IDS": camera.front_camera_ids,
        "GSEDIT_MV_EXTRA_FRONT_CAMERA_JSON": inputs.front_camera,
        "GSEDIT_CANONICAL_FRONT_INDICES": camera.canonical_front_indices,
        "GSEDIT_FRONT_VIEW_ID": camera.front_view_id,
        "GSEDIT_MV_VIEW_COUNT": camera.view_count,
        "GSEDIT_MV_FRONT_MOTION_NPZ": inputs.neutral_motion,
        "GSEDIT_MV_FRONT_MOTION_FIELDS": camera.motion_fields,
        "GSEDIT_MV_SIDE_MOTION_NPZ": inputs.side_motion,
        "GSEDIT_MV_SIDE_MOTION_FIELDS": camera.motion_fields,
        "ABLATION": runtime_ablation,
        "ABLATION_EFFECTIVE": context.recipe.ablation,
        "ABLATION_NO_GRADIENT_MODULATION": (
            "0" if context.recipe.gradient_modulation_enabled else "1"
        ),
        "ABLATION_NO_ANIM_LOSS": (
            "0" if context.recipe.animation_preservation_enabled else "1"
        ),
        "ABLATION_DISABLE_DISTRIBUTION_KINEMATIC": (
            "0" if context.recipe.animation_preservation_enabled else "1"
        ),
        "ABLATION_NO_ADAPTIVE_SUBDIVISION": (
            "0" if context.recipe.adaptive_subdivision_enabled else "1"
        ),
        "ABLATION_NO_EDITABILITY_MAPS": (
            "0" if context.recipe.editability_maps_enabled else "1"
        ),
        "ABLATION_SOURCE_MESH_RETAINED": (
            "0" if context.recipe.target_mesh_refinement_enabled else "1"
        ),
    }
    if context.recipe.recipe_id.startswith("emms_dev_"):
        from emma.development.experiment import experiment_environment_bindings

        bindings.update(experiment_environment_bindings(context.recipe.recipe_id))
    return _environment_builder(
        run_id=execution_cache_run_id(run_id, context.recipe.recipe_id),
        gpu=gpu,
        output_root=paths.root,
        bindings=bindings,
    )


__all__ = ["build_optimization_environment"]
