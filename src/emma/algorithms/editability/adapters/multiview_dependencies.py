"""Install shared EMMS functions under canonical map multiview assembly."""

from __future__ import annotations

from types import ModuleType
from emma.algorithms.morphing.objectives.multiview import view_selection
from emma.algorithms.morphing.optimizer.views import scene_cameras as camera_inventory
from emma.algorithms.morphing.optimizer.rig import motion_pose
from emma.algorithms.morphing.optimizer.views import reference_camera
from emma.algorithms.morphing.optimizer.views import rgb_tensor as rgb_loader
from emma.algorithms.morphing.optimizer.views import saved_camera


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
            camera_inventory.iter_ga_scene_cameras_all_splits
        ),
        "parse_ga_scene_camera_id": camera_inventory.parse_ga_scene_camera_id,
        "parse_ga_scene_timestep": camera_inventory.parse_ga_scene_timestep,
        "load_ga_scene_motion_pose": motion_pose.load_ga_scene_motion_pose,
        "pick_reference_scene_camera": (
            reference_camera.pick_reference_scene_camera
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
__all__ = [
    "MapMultiviewDependencyReuseError",
    "install_multiview_dependencies",
]
