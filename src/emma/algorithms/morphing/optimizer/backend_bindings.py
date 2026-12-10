"""Connect EMMA's optimization code to the pinned GaussianAvatar runtime."""

from __future__ import annotations

import sys
from inspect import unwrap
from types import ModuleType


class BindingError(RuntimeError):
    """A framework dependency differs from the one used by the optimizer."""


def _install(detached, implementation, names, *, inject=(), verify=()):
    """Use the optimizer's framework objects and check shared dependencies."""

    dependencies = {name: getattr(detached, name) for name in (*inject, *verify)}
    vars(implementation).update((name, dependencies[name]) for name in inject)
    functions = {name: getattr(implementation, name) for name in names}
    for name, function in functions.items():
        namespace = unwrap(function).__globals__
        for dependency, expected in (dependencies | functions).items():
            if dependency in unwrap(function).__code__.co_names and namespace.get(dependency) is not expected:
                raise BindingError(
                    f"{implementation.__name__}.{name} uses a different {dependency}"
                )
    if any(vars(implementation).get(name) is not dependencies[name] for name in dependencies):
        raise BindingError(f"framework dependency mismatch in {implementation.__name__}")
    vars(detached).update(functions)


def install_runtime_overrides(detached: ModuleType) -> None:
    """Bind the renderer, losses, and neutral-pose optimizer after the GA import."""

    from emma.algorithms.editability.source import hair_render
    from emma.algorithms.morphing.objectives import (
        human_distribution,
        mesh_constraints,
        photometric,
        route_gradients,
        source_anchor,
    )
    from emma.algorithms.morphing.objectives.multiview import loss, masks, mesh
    from emma.algorithms.morphing.optimizer import parameters
    from emma.algorithms.morphing.optimizer.rig import (
        canonical_geometry,
        checkpoint,
        gaussian_bindings,
        pose,
    )
    from emma.algorithms.morphing.optimizer.views import (
        cameras,
        canonical_targets,
        gaussian_render,
        scene_multiview,
        source_guidance,
        targets,
    )
    from emma.rendering import camera_geometry, flame

    _install(detached, route_gradients, ("apply_per_gaussian_route_gradients",))
    _install(detached, photometric, (
        "weighted_l1_loss",
        "weighted_image_gradient_loss",
        "weighted_spurious_gradient_loss",
        "l1_loss",
        "ssim",
        "canonical_mvc_sh_smooth_regularization",
    ))
    _install(detached, source_anchor, (
        "capture_source_anchor_reference",
        "trim_source_anchor_reference",
        "source_anchor_edit_weights",
        "select_source_anchor_edit_signal",
        "source_anchor_regularization",
    ))
    _install(detached, human_distribution, (
        "gaussian_per_face_deviation",
        "gaussian_per_face_residual",
        "human_distribution_prior_regularization",
    ))
    _install(detached, masks, (
        "canonical_mvc_alpha_edge_map",
        "canonical_mvc_masked_mean",
        "canonical_mvc_mesh_outside_weight",
        "canonical_mvc_lowpass",
        "canonical_mvc_sample_gaussian_scalar_from_render_ids",
        "canonical_mvc_target_tensor",
        "canonical_mvc_token_list",
        "canonical_mvc_is_front",
        "parse_index_set",
        "canonical_mvc_load_gaussian_mask_scores",
    ))
    _install(detached, loss, (
        "masked_ssim_inputs",
        "canonical_mvc_prepare_depth",
        "canonical_mvc_depth_to_normal",
        "canonical_mvc_deform_boundary_weight",
        "canonical_mvc_weighted_alpha_tv",
        "canonical_mvc_mesh_deficit_weight",
        "canonical_mvc_mesh_alpha_fill_loss",
        "_canonical_mvc_report_scalar",
        "_materialize_deferred_scalar_lists",
        "canonical_mvc_monitor_loss",
        "cache_canonical_mvc_targets_on_device",
        "render_gaussian_alpha_map",
    ))
    _install(detached, gaussian_render, ("render",), verify=(
        "GaussianRasterizationSettings", "GaussianRasterizer", "eval_sh",
    ))
    _install(detached, flame, (
        "replace_flame_shape_static_from_npz", "apply_external_flame_motion_fields",
    ))
    _install(detached, canonical_geometry, ("apply_canonical_geometry_to_gaussians",), inject=(
        "replace_flame_shape_static_from_npz",
        "apply_external_flame_motion_fields",
        "keep_only_selected_source_flame_motion_fields",
        "replace_flame_template_with_obj",
    ))
    _install(detached, parameters, (
        "create_avatar_gaussians",
        "apply_sh_control_flags",
        "freeze_gaussian_param_groups",
        "apply_gaussian_freeze_flags",
        "remember_optimizer_base_lrs",
        "apply_canonical_mvc_schedule",
    ), inject=("FlameGaussianModel", "GaussianModel"))
    _install(detached, camera_geometry, (
        "focal2fov", "build_minicam_from_c2w", "build_minicam_from_transforms_frame",
    ), inject=("MiniCam",))
    _install(detached, mesh_constraints, (
        "apply_runtime_mesh_outside_geometry_contraction",
        "init_runtime_mesh_responsibility",
        "accumulate_runtime_mesh_responsibility",
    ))
    _install(detached, mesh, (
        "canonical_mvc_load_textured_obj",
        "canonical_mvc_render_textured_mesh",
        "canonical_mvc_project_gaussian_scores",
    ))
    _install(detached, checkpoint, ("ensure_gaussian_trainable_tensors", "load_checkpoint"))
    _install(detached, source_guidance, (
        "build_canonical_mvc_source_alpha_reference", "build_mv_source_guidance_reference",
    ), inject=(
        "FlameGaussianModel",
        "GaussianModel",
        "load_checkpoint",
        "replace_flame_shape_static_from_npz",
        "replace_flame_template_with_obj",
    ))
    _install(detached, cameras, (
        "get_target_center",
        "build_minicam_from_saved_json",
        "parse_ga_scene_camera_id",
        "parse_ga_scene_timestep",
        "iter_ga_scene_cameras_all_splits",
        "find_ga_scene_external_gt_path",
        "canonical_mvc_cam_id_from_item_name",
        "canonical_mvc_format_cam_path",
        "pick_reference_scene_camera",
        "canonical_mvc_vhap_fit_key",
        "canonical_mvc_find_vhap_fit_mesh",
        "canonical_mvc_collect_per_view_vhap_fits",
        "canonical_mvc_lookup_per_view_vhap_fit",
    ), inject=("MiniCam", "os", "glob", "re"))
    _install(detached, targets, (
        "load_static_gaussian_scalar_map",
        "load_static_gaussian_rgb_map",
        "load_rgb_tensor_resized",
        "load_gray_tensor_resized",
        "canonical_mvc_target_foreground",
        "canonical_mvc_build_front_focus_mask",
        "canonical_mvc_load_front_flow_face_scores",
        "canonical_mvc_load_external_teacher_target",
    ), inject=("Image", "np", "torch", "os", "canonical_mvc_cam_id_from_item_name", "canonical_mvc_format_cam_path"))
    _install(detached, pose, (
        "load_ga_scene_motion_pose",
        "apply_cached_flame_mesh_state",
        "apply_view_flame_pose",
        "restore_flame_pose",
        "snapshot_flame_pose",
        "capture_flame_mesh_state",
        "install_mv_pose_mesh_state_cache",
    ))
    _install(detached, scene_multiview, ("build_ga_scene_multiview_items",), inject=(
        "time",
        "os",
        "parse_index_set",
        "iter_ga_scene_cameras_all_splits",
        "parse_ga_scene_camera_id",
        "parse_ga_scene_timestep",
        "load_ga_scene_motion_pose",
        "pick_reference_scene_camera",
        "build_minicam_from_saved_json",
        "load_rgb_tensor_resized",
        "find_ga_scene_external_gt_path",
    ))
    _install(detached, hair_render, ("render_current_bound_mesh_alpha",), inject=("torch", "F"))
    _install(detached, canonical_targets, ("precompute_canonical_mvc_targets",), inject=(
        "apply_view_flame_pose",
        "canonical_mvc_build_front_focus_mask",
        "canonical_mvc_collect_per_view_vhap_fits",
        "canonical_mvc_depth_to_normal",
        "canonical_mvc_is_front",
        "canonical_mvc_load_external_teacher_target",
        "canonical_mvc_load_front_flow_face_scores",
        "canonical_mvc_load_gaussian_mask_scores",
        "canonical_mvc_load_textured_obj",
        "canonical_mvc_lookup_per_view_vhap_fit",
        "canonical_mvc_prepare_depth",
        "canonical_mvc_project_front_flow",
        "canonical_mvc_project_gaussian_scores",
        "canonical_mvc_render_textured_mesh",
        "render",
        "render_current_bound_mesh_alpha",
        "render_gaussian_alpha_map",
        "restore_flame_pose",
        "snapshot_flame_pose",
        "np",
        "os",
        "torch",
    ))

    model = sys.modules["scene.flame_gaussian_model"]
    model.compute_face_orientation = gaussian_bindings.compute_face_orientation
    for name in (
        "get_base_static_offset", "get_delta_static_offset", "get_total_static_offset",
        "update_mesh_properties", "select_mesh_by_timestep",
    ):
        setattr(model.FlameGaussianModel, name, getattr(gaussian_bindings, name))
    sys.modules["flame_model.flame"].blend_shapes = gaussian_bindings.blend_shapes
    sys.modules["flame_model.lbs"].vertices2joints = gaussian_bindings.vertices2joints
