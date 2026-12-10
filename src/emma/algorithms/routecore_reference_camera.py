"""Qualified reference-camera selection for RouteCore scene consumers."""

from __future__ import annotations


def pick_reference_scene_camera(scene, timestep=0):
    camera_dataset = scene.getTrainCameras()
    cameras = getattr(camera_dataset, "cameras", camera_dataset)
    if not cameras:
        raise RuntimeError("scene.getTrainCameras() is empty")
    same_ts = [
        camera
        for camera in cameras
        if getattr(camera, "timestep", None) == timestep
    ]
    return same_ts[0] if same_ts else cameras[0]


__all__ = ["pick_reference_scene_camera"]

