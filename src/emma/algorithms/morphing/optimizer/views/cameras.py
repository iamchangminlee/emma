"""Load the saved frontal calibration and locate the avatar center."""

from __future__ import annotations

import json
from pathlib import Path

import torch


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


def build_minicam_from_saved_json(path, reference_cam):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    device = reference_cam.world_view_transform.device
    dtype = reference_cam.world_view_transform.dtype
    from emma.rendering.camera_geometry import MiniCam

    cam = MiniCam(
        width=int(data.get("width", data.get("image_width"))),
        height=int(data.get("height", data.get("image_height"))),
        fovy=float(data["fovy"]),
        fovx=float(data["fovx"]),
        znear=float(data.get("znear", getattr(reference_cam, "znear", 0.01))),
        zfar=float(data.get("zfar", getattr(reference_cam, "zfar", 100.0))),
        world_view_transform=torch.tensor(
            data["world_view_transform"], device=device, dtype=dtype
        ),
        full_proj_transform=torch.tensor(
            data["full_proj_transform"], device=device, dtype=dtype
        ),
        timestep=data.get("timestep", None),
    )
    return cam, str(data.get("image_path", "")), str(data.get("name", "saved_front"))


@torch.no_grad()
def get_target_center(gaussians):
    if hasattr(gaussians, "verts") and gaussians.verts is not None:
        v = gaussians.verts[0] if gaussians.verts.dim() == 3 else gaussians.verts
        return v.mean(dim=0).detach()
    return gaussians.get_xyz.mean(dim=0).detach()
