"""Install shared EMMS functions under canonical map multiview assembly."""

from __future__ import annotations

import inspect
from types import ModuleType

from emma.algorithms.editability.target import hair as native
from emma.algorithms.morphing.objectives.multiview import masks as view_selection
from emma.algorithms.morphing.objectives.multiview import mesh as mesh_loader
from emma.algorithms.morphing.optimizer.rig import checkpoint
from emma.algorithms.morphing.optimizer.rig import pose as motion_pose
from emma.algorithms.morphing.optimizer.views import cameras as saved_camera
from emma.algorithms.morphing.optimizer.views import targets as rgb_loader
from emma.rendering import flame as flame_template


class MapMultiviewDependencyReuseError(RuntimeError):
    """Raised when a multiview dependency cannot be installed exactly."""


def install_multiview_dependencies(detached: ModuleType) -> None:
    namespace = detached.build_ga_scene_multiview_items.__globals__

    motion_globals = namespace["load_ga_scene_motion_pose"].__globals__
    motion_pose.os = motion_globals["os"]
    motion_pose.np = motion_globals["np"]
    motion_pose.torch = motion_globals["torch"]

    saved_globals = namespace["build_minicam_from_saved_json"].__globals__
    saved_camera.json = saved_globals["json"]
    saved_camera.Path = saved_globals["Path"]
    saved_camera.torch = saved_globals["torch"]
    saved_camera.MiniCam = saved_globals["MiniCam"]

    rgb_globals = namespace["load_rgb_tensor_resized"].__globals__
    rgb_loader.Image = rgb_globals["Image"]
    rgb_loader.ToTensor = rgb_globals["ToTensor"]

    replacements = {
        "parse_index_set": view_selection.parse_index_set,
        "iter_ga_scene_cameras_all_splits": (
            saved_camera.iter_ga_scene_cameras_all_splits
        ),
        "parse_ga_scene_camera_id": saved_camera.parse_ga_scene_camera_id,
        "parse_ga_scene_timestep": saved_camera.parse_ga_scene_timestep,
        "load_ga_scene_motion_pose": motion_pose.load_ga_scene_motion_pose,
        "pick_reference_scene_camera": (
            saved_camera.pick_reference_scene_camera
        ),
        "build_minicam_from_saved_json": (
            saved_camera.build_minicam_from_saved_json
        ),
        "load_rgb_tensor_resized": rgb_loader.load_rgb_tensor_resized,
    }
    for name, function in replacements.items():
        namespace[name] = function
        if namespace[name] is not function:
            raise MapMultiviewDependencyReuseError(
                f"multiview dependency function mismatch: {name}"
            )


class MapMeshDependencyReuseError(RuntimeError):
    """Raised when a mesh dependency cannot be installed exactly."""


def install_mesh_dependencies(detached: ModuleType) -> None:
    checkpoint_globals = detached.load_checkpoint.__globals__
    checkpoint.torch = checkpoint_globals["torch"]

    rgb_globals = detached.load_rgb_tensor_resized.__globals__
    rgb_loader.Image = rgb_globals["Image"]
    rgb_loader.ToTensor = rgb_globals["ToTensor"]

    template_globals = inspect.unwrap(
        detached.replace_flame_template_with_obj
    ).__globals__
    flame_template.os = template_globals["os"]
    flame_template.torch = template_globals["torch"]

    loader_globals = detached.canonical_mvc_load_textured_obj.__globals__
    for name in ("Path", "np", "Image", "torch", "F"):
        setattr(mesh_loader, name, loader_globals[name])
    loader_function = mesh_loader.canonical_mvc_load_textured_obj
    for name, expected in (
        ("canonical_mvc_parse_obj_face_token", mesh_loader.canonical_mvc_parse_obj_face_token),
        ("canonical_mvc_load_mtl_texture", mesh_loader.canonical_mvc_load_mtl_texture),
        ("CanonicalMVCTexturedMesh", mesh_loader.CanonicalMVCTexturedMesh),
    ):
        if loader_function.__globals__[name] is not expected:
            raise MapMeshDependencyReuseError(
                f"textured-mesh loader dependency mismatch: {name}"
            )

    render_globals = inspect.unwrap(
        detached.canonical_mvc_render_textured_mesh
    ).__globals__
    for name in ("json", "np", "torch", "F"):
        setattr(mesh_loader, name, render_globals[name])
    if (
        inspect.unwrap(mesh_loader.canonical_mvc_render_textured_mesh)
        .__globals__["CanonicalMVCTexturedMesh"]
        is not mesh_loader.CanonicalMVCTexturedMesh
    ):
        raise MapMeshDependencyReuseError("textured-render mesh class mismatch")

    replacements = {
        "load_checkpoint": checkpoint.load_checkpoint,
        "load_rgb_tensor_resized": rgb_loader.load_rgb_tensor_resized,
        "replace_flame_template_with_obj": flame_template.replace_flame_template_with_obj,
        "canonical_mvc_load_textured_obj": mesh_loader.canonical_mvc_load_textured_obj,
        "canonical_mvc_render_textured_mesh": mesh_loader.canonical_mvc_render_textured_mesh,
    }
    for name, function in replacements.items():
        setattr(detached, name, function)
        if getattr(detached, name) is not function:
            raise MapMeshDependencyReuseError(
                f"mesh dependency function mismatch: {name}"
            )


FUNCTION_NAMES = (
    "fit_max_side",
    "largest_connected_component",
    "project_vertices",
    "rasterize_face_ids",
    "resolve_parser_model",
)
CONSUMER_SYMBOLS = (
    "fit_max_side",
    "largest_connected_component",
    "rasterize_face_ids",
    "resolve_parser_model",
)
DEPENDENCY_NAMES = ("Path", "np", "torch", "Image", "EMS4D_ROOT")


class MapSourceHairTargetHelperReuseError(RuntimeError):
    """Raised when qualified target helpers cannot bind to source hair."""


def install_target_helpers(detached: ModuleType) -> None:
    originals = {name: getattr(detached, name) for name in CONSUMER_SYMBOLS}
    namespaces = {id(inspect.unwrap(value).__globals__) for value in originals.values()}
    if len(namespaces) != 1:
        raise MapSourceHairTargetHelperReuseError(
            "source-hair target helpers do not share one namespace"
        )
    namespace = inspect.unwrap(originals["rasterize_face_ids"]).__globals__
    dependencies = {name: namespace[name] for name in DEPENDENCY_NAMES}
    for name, value in dependencies.items():
        setattr(native, name, value)
    functions = {name: getattr(native, name) for name in FUNCTION_NAMES}
    for function_name, function in functions.items():
        function_globals = inspect.unwrap(function).__globals__
        referenced = set(inspect.unwrap(function).__code__.co_names)
        for name, value in dependencies.items():
            if name in referenced and function_globals.get(name) is not value:
                raise MapSourceHairTargetHelperReuseError(
                    f"target-helper dependency mismatch: {function_name}:{name}"
                )
    if (
        inspect.unwrap(functions["rasterize_face_ids"]).__globals__.get(
            "project_vertices"
        )
        is not functions["project_vertices"]
    ):
        raise MapSourceHairTargetHelperReuseError(
            "target-helper rasterizer projection mismatch"
        )
    for name in CONSUMER_SYMBOLS:
        setattr(detached, name, functions[name])
        if getattr(detached, name) is not functions[name]:
            raise MapSourceHairTargetHelperReuseError(
                f"source-hair target-helper identity mismatch: {name}"
            )
