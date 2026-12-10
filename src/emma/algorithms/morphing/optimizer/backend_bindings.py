"""Install and validate the qualified native RouteCore override set.

This module owns composition only.  Scientific implementations stay in their
focused algorithm modules, while external framework objects are injected from
the already-imported pinned optimizer.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import sys

from types import ModuleType

_CANONICAL_TARGET_DEPENDENCIES = (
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
)

_PER_VIEW_VHAP_DEPENDENCIES = ("os", "re", "glob")

_PER_VIEW_VHAP_SYMBOLS = (
    "canonical_mvc_vhap_fit_key",
    "canonical_mvc_find_vhap_fit_mesh",
    "canonical_mvc_collect_per_view_vhap_fits",
    "canonical_mvc_lookup_per_view_vhap_fit",
)

_FRONT_FLOW_LOADER_DEPENDENCIES = ("os", "np", "torch")

_TEACHER_TARGET_LOADER_DEPENDENCIES = (
    "os",
    "canonical_mvc_cam_id_from_item_name",
    "canonical_mvc_format_cam_path",
    "load_rgb_tensor_resized",
    "load_gray_tensor_resized",
)

_GA_SCENE_MULTIVIEW_DEPENDENCIES = (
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
)

_CAMERA_PATH_DEPENDENCIES = ("os", "glob", "re")

_CAMERA_PATH_SYMBOLS = (
    "find_ga_scene_external_gt_path",
    "canonical_mvc_cam_id_from_item_name",
    "canonical_mvc_format_cam_path",
)

_GA_SCENE_CAMERA_INVENTORY_SYMBOLS = (
    "parse_ga_scene_camera_id",
    "parse_ga_scene_timestep",
    "iter_ga_scene_cameras_all_splits",
)

_GRAY_TENSOR_LOADER_DEPENDENCIES = ("Image", "np", "torch")

_SOURCE_GUIDANCE_DEPENDENCIES = (
    "FlameGaussianModel",
    "GaussianModel",
    "load_checkpoint",
    "replace_flame_shape_static_from_npz",
    "replace_flame_template_with_obj",
)

_CANONICAL_GEOMETRY_DEPENDENCIES = (
    "replace_flame_shape_static_from_npz",
    "apply_external_flame_motion_fields",
    "keep_only_selected_source_flame_motion_fields",
    "replace_flame_template_with_obj",
)

_MODEL_CREATION_DEPENDENCIES = ("FlameGaussianModel", "GaussianModel")

_CAMERA_GEOMETRY_SYMBOLS = (
    "focal2fov",
    "pick_reference_scene_camera",
    "build_minicam_from_c2w",
    "build_minicam_from_transforms_frame",
)


def _install_static_gaussian_map_loaders(
    detached: ModuleType,
    scalar_loader: Callable[..., object],
    rgb_loader: Callable[..., object],
    *,
    error_type: type[RuntimeError],
) -> None:
    """Install the approved static per-Gaussian map loaders."""

    detached.load_static_gaussian_scalar_map = scalar_loader
    detached.load_static_gaussian_rgb_map = rgb_loader
    object_checks = {
        "scalar": detached.load_static_gaussian_scalar_map is scalar_loader,
        "rgb": detached.load_static_gaussian_rgb_map is rgb_loader,
    }
    if not all(object_checks.values()):
        raise error_type(f"native static Gaussian-map object mismatch: {object_checks}")


def _install_gaussian_renderer(
    detached: ModuleType,
    implementation: Callable[..., object],
    *,
    error_type: type[RuntimeError],
) -> None:
    """Install rendering while retaining the pinned external rasterizer."""

    dependency_checks = {
        "settings": implementation.__globals__["GaussianRasterizationSettings"]
        is detached.GaussianRasterizationSettings,
        "rasterizer": implementation.__globals__["GaussianRasterizer"] is detached.GaussianRasterizer,
        "eval_sh": implementation.__globals__["eval_sh"] is detached.eval_sh,
    }
    if not all(dependency_checks.values()):
        raise error_type(f"native Gaussian-render dependency object mismatch: {dependency_checks}")
    detached.render = implementation


def _install_flame_identity_and_motion(
    detached: ModuleType,
    identity_implementation: Callable[..., object],
    motion_implementation: Callable[..., object],
    *,
    error_type: type[RuntimeError],
) -> None:
    """Install the approved FLAME identity and external-motion functions."""

    detached.replace_flame_shape_static_from_npz = identity_implementation
    if detached.replace_flame_shape_static_from_npz is not identity_implementation:
        raise error_type("native FLAME identity object mismatch")
    detached.apply_external_flame_motion_fields = motion_implementation
    if detached.apply_external_flame_motion_fields is not motion_implementation:
        raise error_type("native FLAME motion object mismatch")


def _install_view_selection(
    detached: ModuleType,
    *,
    token_list: Callable[..., object],
    is_front: Callable[..., object],
    index_set_parser: Callable[..., object],
    error_type: type[RuntimeError],
) -> None:
    """Install canonical-view selection helpers in historical order."""

    detached.canonical_mvc_token_list = token_list
    detached.canonical_mvc_is_front = is_front
    detached.parse_index_set = index_set_parser
    if detached.parse_index_set is not index_set_parser:
        raise error_type("native index-set parser object mismatch")


def _install_camera_geometry(
    detached: ModuleType,
    native_module: ModuleType,
    *,
    error_type: type[RuntimeError],
) -> None:
    """Install camera geometry using the detached external MiniCam class."""

    native_module.MiniCam = detached.MiniCam
    dependency_checks = {"MiniCam": native_module.MiniCam is detached.MiniCam}
    if not all(dependency_checks.values()):
        raise error_type(f"native camera-geometry dependency object mismatch: {dependency_checks}")
    for name in _CAMERA_GEOMETRY_SYMBOLS:
        setattr(detached, name, getattr(native_module, name))


def _install_target_center(
    detached: ModuleType,
    implementation: Callable[..., object],
    *,
    error_type: type[RuntimeError],
) -> None:
    """Install the approved target-center implementation."""

    detached.get_target_center = implementation
    if detached.get_target_center is not implementation:
        raise error_type("native target-center object mismatch")


def _install_canonical_geometry_application(
    detached: ModuleType,
    native_module: ModuleType,
    *,
    error_type: type[RuntimeError],
) -> None:
    """Install canonical-geometry application with exact runtime objects."""

    dependencies = {name: getattr(detached, name) for name in _CANONICAL_GEOMETRY_DEPENDENCIES}
    for name, dependency in dependencies.items():
        setattr(native_module, name, dependency)
    native_application = native_module.apply_canonical_geometry_to_gaussians
    dependency_checks = {
        name: native_application.__globals__[name] is dependency
        for name, dependency in dependencies.items()
    }
    if not all(dependency_checks.values()):
        raise error_type(f"native canonical-geometry dependency object mismatch: {dependency_checks}")
    detached.apply_canonical_geometry_to_gaussians = native_application


def _install_model_creation(
    detached: ModuleType,
    native_module: ModuleType,
    *,
    error_type: type[RuntimeError],
) -> None:
    """Install avatar-model creation with exact external constructors."""

    dependencies = {name: getattr(detached, name) for name in _MODEL_CREATION_DEPENDENCIES}
    for name, dependency in dependencies.items():
        setattr(native_module, name, dependency)
    native_creation = native_module.create_avatar_gaussians
    dependency_checks = {
        name: native_creation.__globals__[name] is dependency for name, dependency in dependencies.items()
    }
    if not all(dependency_checks.values()):
        raise error_type(f"native model-creation constructor object mismatch: {dependency_checks}")
    detached.create_avatar_gaussians = native_creation


def _install_source_guidance_builders(
    detached: ModuleType,
    source_alpha_module: ModuleType,
    multiview_guidance_module: ModuleType,
    *,
    error_type: type[RuntimeError],
) -> None:
    """Install source-alpha and multiview source-guidance builders."""

    dependencies = {name: getattr(detached, name) for name in _SOURCE_GUIDANCE_DEPENDENCIES}
    for name, dependency in dependencies.items():
        setattr(source_alpha_module, name, dependency)
    source_alpha_builder = source_alpha_module.build_canonical_mvc_source_alpha_reference
    source_alpha_checks = {
        name: source_alpha_builder.__globals__[name] is dependency
        for name, dependency in dependencies.items()
    }
    if not all(source_alpha_checks.values()):
        raise error_type(f"native source-alpha reference dependency object mismatch: {source_alpha_checks}")
    detached.build_canonical_mvc_source_alpha_reference = source_alpha_builder
    if detached.build_canonical_mvc_source_alpha_reference is not source_alpha_builder:
        raise error_type("native source-alpha reference function object mismatch")

    for name, dependency in dependencies.items():
        setattr(multiview_guidance_module, name, dependency)
    multiview_guidance_builder = multiview_guidance_module.build_mv_source_guidance_reference
    multiview_guidance_checks = {
        name: multiview_guidance_builder.__globals__[name] is dependency
        for name, dependency in dependencies.items()
    }
    if not all(multiview_guidance_checks.values()):
        raise error_type(
            f"native MV source-guidance reference dependency object mismatch: {multiview_guidance_checks}"
        )
    detached.build_mv_source_guidance_reference = multiview_guidance_builder
    if detached.build_mv_source_guidance_reference is not multiview_guidance_builder:
        raise error_type("native MV source-guidance reference function object mismatch")


def _install_ga_scene_input_primitives(
    detached: ModuleType,
    saved_camera_module: ModuleType,
    camera_inventory_module: ModuleType,
    gray_loader_module: ModuleType,
    *,
    motion_pose_loader: Callable[..., object],
    rgb_loader: Callable[..., object],
    error_type: type[RuntimeError],
) -> None:
    """Install the qualified GA-scene camera and image input primitives."""

    saved_camera_module.MiniCam = detached.MiniCam
    detached.build_minicam_from_saved_json = saved_camera_module.build_minicam_from_saved_json
    detached.load_ga_scene_motion_pose = motion_pose_loader

    inventory_functions = {
        name: getattr(camera_inventory_module, name) for name in _GA_SCENE_CAMERA_INVENTORY_SYMBOLS
    }
    for name, implementation in inventory_functions.items():
        setattr(detached, name, implementation)
    inventory_checks = {
        name: getattr(detached, name) is implementation
        for name, implementation in inventory_functions.items()
    }
    if not all(inventory_checks.values()):
        raise error_type(f"native GA-scene camera inventory object mismatch: {inventory_checks}")

    detached.load_rgb_tensor_resized = rgb_loader
    if detached.load_rgb_tensor_resized is not rgb_loader:
        raise error_type("native RGB tensor loader object mismatch")

    gray_dependencies = {name: getattr(detached, name) for name in _GRAY_TENSOR_LOADER_DEPENDENCIES}
    for name, dependency in gray_dependencies.items():
        setattr(gray_loader_module, name, dependency)
    gray_loader = gray_loader_module.load_gray_tensor_resized
    gray_dependency_checks = {
        name: gray_loader.__globals__[name] is dependency for name, dependency in gray_dependencies.items()
    }
    if not all(gray_dependency_checks.values()):
        raise error_type(
            f"native grayscale tensor-loader dependency object mismatch: {gray_dependency_checks}"
        )
    detached.load_gray_tensor_resized = gray_loader
    if detached.load_gray_tensor_resized is not gray_loader:
        raise error_type("native grayscale tensor-loader function object mismatch")


def _install_camera_path_helpers(
    detached: ModuleType,
    native_module: ModuleType,
    *,
    error_type: type[RuntimeError],
) -> None:
    """Install native camera-path helpers with their exact dependencies."""

    dependencies = {name: getattr(detached, name) for name in _CAMERA_PATH_DEPENDENCIES}
    for name, dependency in dependencies.items():
        setattr(native_module, name, dependency)
    functions = {name: getattr(native_module, name) for name in _CAMERA_PATH_SYMBOLS}
    dependency_checks = {
        f"{function_name}:{dependency_name}": (function.__globals__[dependency_name] is dependency)
        for function_name, function in functions.items()
        for dependency_name, dependency in dependencies.items()
        if dependency_name in function.__code__.co_names
    }
    if not all(dependency_checks.values()):
        raise error_type(f"native camera-path dependency object mismatch: {dependency_checks}")
    for name, function in functions.items():
        setattr(detached, name, function)
        if getattr(detached, name) is not function:
            raise error_type(f"native camera-path function object mismatch: {name}")


def _install_reference_camera_selector(
    detached: ModuleType,
    implementation: Callable[..., object],
    *,
    error_type: type[RuntimeError],
) -> None:
    """Install the approved reference-camera selector object."""

    detached.pick_reference_scene_camera = implementation
    if detached.pick_reference_scene_camera is not implementation:
        raise error_type("native reference-camera selector function object mismatch")


def _install_ga_scene_multiview_builder(
    detached: ModuleType,
    native_module: ModuleType,
    *,
    error_type: type[RuntimeError],
) -> None:
    """Install the GA-scene multiview builder with exact runtime inputs."""

    dependencies = {name: getattr(detached, name) for name in _GA_SCENE_MULTIVIEW_DEPENDENCIES}
    for name, dependency in dependencies.items():
        setattr(native_module, name, dependency)
    native_builder = native_module.build_ga_scene_multiview_items
    dependency_checks = {
        name: native_builder.__globals__[name] is dependency for name, dependency in dependencies.items()
    }
    if not all(dependency_checks.values()):
        raise error_type(f"native GA-scene multiview dependency object mismatch: {dependency_checks}")
    detached.build_ga_scene_multiview_items = native_builder
    if detached.build_ga_scene_multiview_items is not native_builder:
        raise error_type("native GA-scene multiview function object mismatch")


def _install_external_flame_bindings(
    module_registry: Mapping[str, ModuleType],
    *,
    compute_face_orientation: Callable[..., object],
    get_base_static_offset: Callable[..., object],
    get_delta_static_offset: Callable[..., object],
    get_total_static_offset: Callable[..., object],
    update_mesh_properties: Callable[..., object],
    select_mesh_by_timestep: Callable[..., object],
    blend_shapes: Callable[..., object],
    vertices2joints: Callable[..., object],
    error_type: type[RuntimeError],
) -> None:
    """Bind EMMS functions onto already-imported external FLAME classes."""

    flame_gaussian_model = module_registry.get("scene.flame_gaussian_model")
    if flame_gaussian_model is None:
        raise error_type("detached scene.flame_gaussian_model was not imported")
    flame_gaussian_model.compute_face_orientation = compute_face_orientation
    flame_gaussian_model_class = getattr(flame_gaussian_model, "FlameGaussianModel", None)
    if flame_gaussian_model_class is None:
        raise error_type("detached scene.flame_gaussian_model.FlameGaussianModel is missing")
    flame_gaussian_model_class.get_base_static_offset = get_base_static_offset
    flame_gaussian_model_class.get_delta_static_offset = get_delta_static_offset
    flame_gaussian_model_class.get_total_static_offset = get_total_static_offset
    flame_gaussian_model_class.update_mesh_properties = update_mesh_properties
    flame_gaussian_model_class.select_mesh_by_timestep = select_mesh_by_timestep
    flame_module = module_registry.get("flame_model.flame")
    if flame_module is None:
        raise error_type("detached flame_model.flame was not imported")
    flame_module.blend_shapes = blend_shapes
    lbs_module = module_registry.get("flame_model.lbs")
    if lbs_module is None:
        raise error_type("detached flame_model.lbs was not imported")
    lbs_module.vertices2joints = vertices2joints


def _install_front_flow_loader(
    detached: ModuleType,
    native_module: ModuleType,
    *,
    error_type: type[RuntimeError],
) -> None:
    """Install the front-flow face-score loader with exact dependencies."""

    dependencies = {name: getattr(detached, name) for name in _FRONT_FLOW_LOADER_DEPENDENCIES}
    for name, dependency in dependencies.items():
        setattr(native_module, name, dependency)
    native_loader = native_module.canonical_mvc_load_front_flow_face_scores
    dependency_checks = {
        name: native_loader.__globals__[name] is dependency for name, dependency in dependencies.items()
    }
    if not all(dependency_checks.values()):
        raise error_type(f"native front-flow-loader dependency object mismatch: {dependency_checks}")
    detached.canonical_mvc_load_front_flow_face_scores = native_loader
    if detached.canonical_mvc_load_front_flow_face_scores is not native_loader:
        raise error_type("native front-flow-loader function object mismatch")


def _install_teacher_target_loader(
    detached: ModuleType,
    native_module: ModuleType,
    *,
    error_type: type[RuntimeError],
) -> None:
    """Install the external teacher-target loader with exact dependencies."""

    dependencies = {name: getattr(detached, name) for name in _TEACHER_TARGET_LOADER_DEPENDENCIES}
    for name, dependency in dependencies.items():
        setattr(native_module, name, dependency)
    native_loader = native_module.canonical_mvc_load_external_teacher_target
    dependency_checks = {
        name: native_loader.__globals__[name] is dependency for name, dependency in dependencies.items()
    }
    if not all(dependency_checks.values()):
        raise error_type(f"native teacher-target dependency object mismatch: {dependency_checks}")
    detached.canonical_mvc_load_external_teacher_target = native_loader
    if detached.canonical_mvc_load_external_teacher_target is not native_loader:
        raise error_type("native teacher-target function object mismatch")


def _install_per_view_vhap_lookup(
    detached: ModuleType,
    native_module: ModuleType,
    *,
    error_type: type[RuntimeError],
) -> None:
    """Install the mutually linked per-view VHAP lookup functions."""

    dependencies = {name: getattr(detached, name) for name in _PER_VIEW_VHAP_DEPENDENCIES}
    for name, dependency in dependencies.items():
        setattr(native_module, name, dependency)
    functions = {name: getattr(native_module, name) for name in _PER_VIEW_VHAP_SYMBOLS}
    dependency_checks = {
        f"{function_name}:{dependency_name}": (function.__globals__[dependency_name] is dependency)
        for function_name, function in functions.items()
        for dependency_name, dependency in dependencies.items()
        if dependency_name in function.__code__.co_names
    }
    internal_checks = {
        "collect:key": functions["canonical_mvc_collect_per_view_vhap_fits"].__globals__[
            "canonical_mvc_vhap_fit_key"
        ]
        is functions["canonical_mvc_vhap_fit_key"],
        "collect:mesh": functions["canonical_mvc_collect_per_view_vhap_fits"].__globals__[
            "canonical_mvc_find_vhap_fit_mesh"
        ]
        is functions["canonical_mvc_find_vhap_fit_mesh"],
        "lookup:key": functions["canonical_mvc_lookup_per_view_vhap_fit"].__globals__[
            "canonical_mvc_vhap_fit_key"
        ]
        is functions["canonical_mvc_vhap_fit_key"],
    }
    if not all(dependency_checks.values()) or not all(internal_checks.values()):
        raise error_type(
            f"native per-view VHAP dependency object mismatch: {dependency_checks} {internal_checks}"
        )
    for name, function in functions.items():
        setattr(detached, name, function)
        if getattr(detached, name) is not function:
            raise error_type(f"native per-view VHAP function object mismatch: {name}")


def _install_runtime_controls(
    detached: ModuleType,
    *,
    remember_optimizer_base_lrs: Callable[..., object],
    apply_canonical_mvc_schedule: Callable[..., object],
    canonical_mvc_sh_smooth_regularization: Callable[..., object],
    canonical_mvc_target_foreground: Callable[..., object],
    canonical_mvc_build_front_focus_mask: Callable[..., object],
    error_type: type[RuntimeError],
) -> None:
    """Install schedule and regularization controls in historical order."""

    detached.remember_optimizer_base_lrs = remember_optimizer_base_lrs
    detached.apply_canonical_mvc_schedule = apply_canonical_mvc_schedule
    lr_schedule_checks = {
        "remember_optimizer_base_lrs": (
            detached.remember_optimizer_base_lrs is remember_optimizer_base_lrs
        ),
        "apply_canonical_mvc_schedule": (
            detached.apply_canonical_mvc_schedule is apply_canonical_mvc_schedule
        ),
    }
    if not all(lr_schedule_checks.values()):
        raise error_type(f"native LR-schedule function object mismatch: {lr_schedule_checks}")
    detached.canonical_mvc_sh_smooth_regularization = canonical_mvc_sh_smooth_regularization
    if detached.canonical_mvc_sh_smooth_regularization is not canonical_mvc_sh_smooth_regularization:
        raise error_type("native SH-rest smooth-regularizer function object mismatch")
    detached.canonical_mvc_target_foreground = canonical_mvc_target_foreground
    detached.canonical_mvc_build_front_focus_mask = canonical_mvc_build_front_focus_mask
    front_focus_mask_checks = {
        "canonical_mvc_target_foreground": (
            detached.canonical_mvc_target_foreground is canonical_mvc_target_foreground
        ),
        "canonical_mvc_build_front_focus_mask": (
            detached.canonical_mvc_build_front_focus_mask is canonical_mvc_build_front_focus_mask
        ),
    }
    if not all(front_focus_mask_checks.values()):
        raise error_type(f"native front-focus-mask function object mismatch: {front_focus_mask_checks}")


def _install_bound_mesh_alpha_renderer(
    detached: ModuleType,
    native_module: ModuleType,
    *,
    error_type: type[RuntimeError],
) -> None:
    """Install the bound-mesh alpha renderer and its dependencies."""
    native_module.torch = detached.torch
    native_module.F = detached.F
    native_render = native_module.render_current_bound_mesh_alpha
    native_globals = native_render.__wrapped__.__globals__
    dependency_checks = {
        "torch": native_globals["torch"] is detached.torch,
        "F": native_globals["F"] is detached.F,
    }
    if not all(dependency_checks.values()):
        raise error_type(f"native bound-mesh alpha dependency object mismatch: {dependency_checks}")
    detached.render_current_bound_mesh_alpha = native_render
    if detached.render_current_bound_mesh_alpha is not native_render:
        raise error_type("native bound-mesh alpha function object mismatch")


def _install_canonical_target_precomputation(
    detached: ModuleType,
    native_module: ModuleType,
    *,
    error_type: type[RuntimeError],
) -> None:
    """Bind canonical-target precomputation after its dependencies exist."""

    dependencies = {name: getattr(detached, name) for name in _CANONICAL_TARGET_DEPENDENCIES}
    for name, dependency in dependencies.items():
        setattr(native_module, name, dependency)
    native_precompute = native_module.precompute_canonical_mvc_targets
    dependency_checks = {
        name: native_precompute.__wrapped__.__globals__[name] is dependency
        for name, dependency in dependencies.items()
    }
    if not all(dependency_checks.values()):
        raise error_type(f"native canonical-target dependency object mismatch: {dependency_checks}")
    detached.precompute_canonical_mvc_targets = native_precompute
    if detached.precompute_canonical_mvc_targets is not native_precompute:
        raise error_type("native canonical-target function object mismatch")


def install_runtime_overrides(detached: ModuleType) -> None:
    """Bind EMMA implementations after the renderer initializes, preserving import order."""
    from emma.algorithms.morphing.optimizer.backend import RouteCoreBackendError
    from emma.algorithms.morphing.objectives.route_gradients import apply_per_gaussian_route_gradients
    from emma.algorithms.morphing.objectives.photometric import (
        weighted_image_gradient_loss,
        weighted_l1_loss,
        weighted_spurious_gradient_loss,
    )
    from emma.algorithms.morphing.objectives.source_anchor import (
        capture_source_anchor_reference,
        select_source_anchor_edit_signal,
        source_anchor_edit_weights,
        source_anchor_regularization,
        trim_source_anchor_reference,
    )
    from emma.algorithms.morphing.objectives.human_distribution import (
        gaussian_per_face_deviation,
        gaussian_per_face_residual,
        human_distribution_prior_regularization,
    )

    from emma.algorithms.morphing.objectives.multiview.masks import (
        canonical_mvc_alpha_edge_map,
        canonical_mvc_masked_mean,
        canonical_mvc_mesh_outside_weight,
    )
    from emma.algorithms.morphing.objectives.multiview.tensor_ops import (
        canonical_mvc_lowpass,
        canonical_mvc_sample_gaussian_scalar_from_render_ids,
        canonical_mvc_target_tensor,
    )
    from emma.algorithms.morphing.objectives.multiview.loss_terms import (
        _canonical_mvc_report_scalar,
        _materialize_deferred_scalar_lists,
        canonical_mvc_deform_boundary_weight,
        canonical_mvc_depth_to_normal,
        canonical_mvc_mesh_alpha_fill_loss,
        canonical_mvc_mesh_deficit_weight,
        canonical_mvc_prepare_depth,
        canonical_mvc_weighted_alpha_tv,
        masked_ssim_inputs,
    )
    from emma.algorithms.morphing.objectives.image_losses import l1_loss as native_l1_loss, ssim as native_ssim

    from emma.algorithms.morphing.optimizer.views.gaussian_render import render as native_routecore_gaussian_render
    from emma.algorithms.morphing.optimizer.rig import canonical_geometry as native_routecore_canonical_geometry_module
    from emma.algorithms.morphing.optimizer import model_creation as native_routecore_model_creation_module
    from emma.algorithms.morphing.optimizer.views import source_alpha as native_routecore_source_alpha_reference_module
    from emma.algorithms.morphing.optimizer.views import source_guidance as native_routecore_mv_source_guidance_reference_module
    from emma.algorithms.morphing.optimizer.views.reference_camera import (
        pick_reference_scene_camera as native_pick_reference_scene_camera,
    )
    from emma.rendering import camera_geometry as native_routecore_camera_geometry_module
    from emma.algorithms.morphing.optimizer.views.target_center import get_target_center as native_get_target_center

    from emma.algorithms.morphing.optimizer.views import canonical_targets as canonical_targets_module
    from emma.algorithms.editability.source import hair_render as bound_mesh_alpha_module
    from emma.algorithms.morphing.optimizer.lr_schedule import (
        apply_canonical_mvc_schedule,
        remember_optimizer_base_lrs,
    )
    from emma.algorithms.morphing.objectives.sh_smooth import canonical_mvc_sh_smooth_regularization
    from emma.algorithms.morphing.optimizer.views.front_focus import (
        canonical_mvc_build_front_focus_mask,
        canonical_mvc_target_foreground,
    )
    from emma.algorithms.morphing.optimizer.views import front_flow as front_flow_loader_module
    from emma.algorithms.morphing.optimizer.views import teacher_target as teacher_target_module
    from emma.algorithms.morphing.optimizer.views import per_view_vhap as per_view_vhap_module
    from emma.algorithms.morphing.optimizer.views import camera_paths as camera_paths_module
    from emma.algorithms.morphing.optimizer.views import scene_multiview as ga_scene_multiview_module
    from emma.algorithms.morphing.optimizer.views import scene_cameras as ga_scene_camera_inventory_module
    from emma.algorithms.morphing.optimizer.views.rgb_tensor import load_rgb_tensor_resized
    from emma.algorithms.morphing.optimizer.views import gray_tensor as gray_tensor_loader_module
    from emma.algorithms.morphing.optimizer.views.static_maps import (
        load_static_gaussian_rgb_map,
        load_static_gaussian_scalar_map,
    )
    from emma.rendering.flame_identity import replace_flame_shape_static_from_npz
    from emma.rendering.flame_motion import apply_external_flame_motion_fields
    from emma.algorithms.morphing.objectives.multiview.loss import canonical_mvc_monitor_loss
    from emma.algorithms.morphing.objectives.mesh_outside import apply_runtime_mesh_outside_geometry_contraction
    from emma.algorithms.morphing.objectives.mesh_responsibility import (
        accumulate_runtime_mesh_responsibility,
        init_runtime_mesh_responsibility,
    )
    from emma.algorithms.morphing.objectives.multiview.view_selection import (
        canonical_mvc_is_front,
        canonical_mvc_token_list,
        parse_index_set,
    )

    from emma.algorithms.morphing.objectives.multiview.mask_loader import canonical_mvc_load_gaussian_mask_scores
    from emma.algorithms.morphing.objectives.multiview.mesh_loader import canonical_mvc_load_textured_obj
    from emma.algorithms.morphing.objectives.multiview.mesh_render import canonical_mvc_render_textured_mesh
    from emma.algorithms.morphing.objectives.multiview.target_cache import cache_canonical_mvc_targets_on_device
    from emma.algorithms.morphing.objectives.multiview.projection import canonical_mvc_project_gaussian_scores
    from emma.algorithms.morphing.objectives.multiview.alpha_render import render_gaussian_alpha_map
    from emma.algorithms.morphing.optimizer.parameter_controls import (
        apply_gaussian_freeze_flags,
        apply_sh_control_flags,
        freeze_gaussian_param_groups,
    )
    from emma.algorithms.morphing.optimizer.rig.checkpoint import ensure_gaussian_trainable_tensors, load_checkpoint

    from emma.algorithms.morphing.optimizer.rig.motion_pose import load_ga_scene_motion_pose
    from emma.algorithms.morphing.optimizer.rig.pose_state import apply_cached_flame_mesh_state
    from emma.algorithms.morphing.optimizer.rig.pose_application import apply_view_flame_pose, restore_flame_pose
    from emma.algorithms.morphing.optimizer.rig.pose_snapshot import snapshot_flame_pose
    from emma.algorithms.morphing.optimizer.rig.pose_capture import capture_flame_mesh_state
    from emma.algorithms.morphing.optimizer.rig.pose_cache import install_mv_pose_mesh_state_cache
    from emma.algorithms.morphing.optimizer.rig.gaussian_bindings import (
        blend_shapes,
        compute_face_orientation,
        get_base_static_offset,
        get_delta_static_offset,
        get_total_static_offset,
        select_mesh_by_timestep,
        update_mesh_properties,
        vertices2joints,
    )
    from emma.algorithms.morphing.optimizer.views import saved_camera as saved_camera_module

    # Install route-gradient and weighted photometric primitives.
    detached.apply_per_gaussian_route_gradients = apply_per_gaussian_route_gradients
    detached.weighted_l1_loss = weighted_l1_loss
    detached.weighted_image_gradient_loss = weighted_image_gradient_loss
    detached.weighted_spurious_gradient_loss = weighted_spurious_gradient_loss

    # Install the approved source-anchor primitives.
    detached.capture_source_anchor_reference = capture_source_anchor_reference
    detached.trim_source_anchor_reference = trim_source_anchor_reference
    detached.source_anchor_edit_weights = source_anchor_edit_weights
    detached.select_source_anchor_edit_signal = select_source_anchor_edit_signal
    detached.source_anchor_regularization = source_anchor_regularization

    # Install the approved human-distribution regularization primitives.
    detached.gaussian_per_face_deviation = gaussian_per_face_deviation
    detached.gaussian_per_face_residual = gaussian_per_face_residual
    detached.human_distribution_prior_regularization = human_distribution_prior_regularization

    # Install canonical-MVC mask primitives.
    detached.canonical_mvc_alpha_edge_map = canonical_mvc_alpha_edge_map
    detached.canonical_mvc_masked_mean = canonical_mvc_masked_mean
    detached.canonical_mvc_mesh_outside_weight = canonical_mvc_mesh_outside_weight

    # Install canonical-MVC tensor primitives.
    detached.canonical_mvc_lowpass = canonical_mvc_lowpass
    detached.canonical_mvc_sample_gaussian_scalar_from_render_ids = (
        canonical_mvc_sample_gaussian_scalar_from_render_ids
    )
    detached.canonical_mvc_target_tensor = canonical_mvc_target_tensor

    # Install canonical-MVC monitoring and depth primitives.
    detached.masked_ssim_inputs = masked_ssim_inputs
    detached.canonical_mvc_prepare_depth = canonical_mvc_prepare_depth
    detached.canonical_mvc_depth_to_normal = canonical_mvc_depth_to_normal
    detached.canonical_mvc_deform_boundary_weight = canonical_mvc_deform_boundary_weight
    detached.canonical_mvc_weighted_alpha_tv = canonical_mvc_weighted_alpha_tv
    detached.canonical_mvc_mesh_deficit_weight = canonical_mvc_mesh_deficit_weight
    detached.canonical_mvc_mesh_alpha_fill_loss = canonical_mvc_mesh_alpha_fill_loss
    detached._canonical_mvc_report_scalar = _canonical_mvc_report_scalar
    detached._materialize_deferred_scalar_lists = _materialize_deferred_scalar_lists

    # Install the approved base image-loss functions.
    detached.l1_loss = native_l1_loss
    detached.ssim = native_ssim

    _install_static_gaussian_map_loaders(
        detached,
        load_static_gaussian_scalar_map,
        load_static_gaussian_rgb_map,
        error_type=RouteCoreBackendError,
    )

    _install_gaussian_renderer(detached, native_routecore_gaussian_render, error_type=RouteCoreBackendError)

    _install_flame_identity_and_motion(
        detached,
        replace_flame_shape_static_from_npz,
        apply_external_flame_motion_fields,
        error_type=RouteCoreBackendError,
    )

    _install_canonical_geometry_application(
        detached, native_routecore_canonical_geometry_module, error_type=RouteCoreBackendError
    )

    _install_model_creation(
        detached, native_routecore_model_creation_module, error_type=RouteCoreBackendError
    )

    _install_camera_geometry(
        detached, native_routecore_camera_geometry_module, error_type=RouteCoreBackendError
    )

    _install_target_center(detached, native_get_target_center, error_type=RouteCoreBackendError)

    # Install the approved canonical-MVC monitor loss.
    detached.canonical_mvc_monitor_loss = canonical_mvc_monitor_loss

    # Install runtime mesh contraction and responsibility state helpers.
    detached.apply_runtime_mesh_outside_geometry_contraction = (
        apply_runtime_mesh_outside_geometry_contraction
    )
    detached.init_runtime_mesh_responsibility = init_runtime_mesh_responsibility
    detached.accumulate_runtime_mesh_responsibility = accumulate_runtime_mesh_responsibility

    _install_view_selection(
        detached,
        token_list=canonical_mvc_token_list,
        is_front=canonical_mvc_is_front,
        index_set_parser=parse_index_set,
        error_type=RouteCoreBackendError,
    )

    # Install canonical target loading, caching, projection, and rendering.
    detached.canonical_mvc_load_gaussian_mask_scores = canonical_mvc_load_gaussian_mask_scores
    detached.canonical_mvc_load_textured_obj = canonical_mvc_load_textured_obj
    detached.canonical_mvc_render_textured_mesh = canonical_mvc_render_textured_mesh
    detached.cache_canonical_mvc_targets_on_device = cache_canonical_mvc_targets_on_device
    detached.canonical_mvc_project_gaussian_scores = canonical_mvc_project_gaussian_scores
    detached.render_gaussian_alpha_map = render_gaussian_alpha_map

    # Install Gaussian SH, freeze, trainability, and checkpoint controls.
    detached.apply_sh_control_flags = apply_sh_control_flags
    detached.freeze_gaussian_param_groups = freeze_gaussian_param_groups
    detached.apply_gaussian_freeze_flags = apply_gaussian_freeze_flags
    detached.ensure_gaussian_trainable_tensors = ensure_gaussian_trainable_tensors
    detached.load_checkpoint = load_checkpoint

    _install_source_guidance_builders(
        detached,
        native_routecore_source_alpha_reference_module,
        native_routecore_mv_source_guidance_reference_module,
        error_type=RouteCoreBackendError,
    )

    _install_ga_scene_input_primitives(
        detached,
        saved_camera_module,
        ga_scene_camera_inventory_module,
        gray_tensor_loader_module,
        motion_pose_loader=load_ga_scene_motion_pose,
        rgb_loader=load_rgb_tensor_resized,
        error_type=RouteCoreBackendError,
    )

    _install_camera_path_helpers(detached, camera_paths_module, error_type=RouteCoreBackendError)

    _install_reference_camera_selector(
        detached, native_pick_reference_scene_camera, error_type=RouteCoreBackendError
    )

    _install_ga_scene_multiview_builder(
        detached, ga_scene_multiview_module, error_type=RouteCoreBackendError
    )

    # Install EMMS pose-state helpers on the detached optimizer.
    detached.apply_cached_flame_mesh_state = apply_cached_flame_mesh_state
    detached.apply_view_flame_pose = apply_view_flame_pose
    detached.restore_flame_pose = restore_flame_pose
    detached.snapshot_flame_pose = snapshot_flame_pose
    detached.capture_flame_mesh_state = capture_flame_mesh_state
    detached.install_mv_pose_mesh_state_cache = install_mv_pose_mesh_state_cache

    _install_external_flame_bindings(
        sys.modules,
        compute_face_orientation=compute_face_orientation,
        get_base_static_offset=get_base_static_offset,
        get_delta_static_offset=get_delta_static_offset,
        get_total_static_offset=get_total_static_offset,
        update_mesh_properties=update_mesh_properties,
        select_mesh_by_timestep=select_mesh_by_timestep,
        blend_shapes=blend_shapes,
        vertices2joints=vertices2joints,
        error_type=RouteCoreBackendError,
    )

    _install_front_flow_loader(detached, front_flow_loader_module, error_type=RouteCoreBackendError)

    _install_teacher_target_loader(detached, teacher_target_module, error_type=RouteCoreBackendError)

    _install_per_view_vhap_lookup(detached, per_view_vhap_module, error_type=RouteCoreBackendError)

    _install_bound_mesh_alpha_renderer(detached, bound_mesh_alpha_module, error_type=RouteCoreBackendError)

    _install_runtime_controls(
        detached,
        remember_optimizer_base_lrs=remember_optimizer_base_lrs,
        apply_canonical_mvc_schedule=apply_canonical_mvc_schedule,
        canonical_mvc_sh_smooth_regularization=canonical_mvc_sh_smooth_regularization,
        canonical_mvc_target_foreground=canonical_mvc_target_foreground,
        canonical_mvc_build_front_focus_mask=canonical_mvc_build_front_focus_mask,
        error_type=RouteCoreBackendError,
    )

    _install_canonical_target_precomputation(
        detached, canonical_targets_module, error_type=RouteCoreBackendError
    )
