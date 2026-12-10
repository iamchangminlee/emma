"""Camera construction for EMMS evaluation views."""

from __future__ import annotations

import torch

from emma.external.gaussian_avatar import gaussian_avatar_module


# Bound to the detached scientific runtime's exact MiniCam class after its
# scene loader completes. Camera-set assembly remains EMMS-owned below.
MiniCam = None

GRAPHICS_UTILS_SHA256 = (
    "e508506c5ef0e3eb996fb4b75bfe9a4dac06ae7597dc2e9958534609db0e23d1"
)
_graphics = gaussian_avatar_module(
    "utils.graphics_utils", sha256=GRAPHICS_UTILS_SHA256
)
getProjectionMatrix = _graphics.getProjectionMatrix
focal2fov = _graphics.focal2fov


def install_minicam(minicam_class):
    """Install the pinned MiniCam class used to construct evaluation cameras."""

    global MiniCam
    if MiniCam is not None and MiniCam is not minicam_class:
        raise RuntimeError("evaluation MiniCam is already bound to another class")
    MiniCam = minicam_class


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


def build_minicam_from_c2w(c2w, width, height, fovx, fovy, reference_cam, timestep=None):
    view = torch.inverse(c2w)
    world_view_transform = view.transpose(0, 1).contiguous()
    projection_matrix = getProjectionMatrix(
        znear=reference_cam.znear,
        zfar=reference_cam.zfar,
        fovX=fovx,
        fovY=fovy,
    ).transpose(0, 1).to(
        device=world_view_transform.device,
        dtype=world_view_transform.dtype,
    )
    full_proj_transform = world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0)).squeeze(0)
    return MiniCam(
        width=width, height=height, fovy=fovy, fovx=fovx,
        znear=reference_cam.znear, zfar=reference_cam.zfar,
        world_view_transform=world_view_transform,
        full_proj_transform=full_proj_transform,
        timestep=timestep,
    )


def build_minicam_from_transforms_frame(frame, reference_cam):
    device = reference_cam.world_view_transform.device
    w = int(frame["w"])
    h = int(frame["h"])
    fovx = focal2fov(float(frame["fl_x"]), w)
    fovy = focal2fov(float(frame["fl_y"]), h)
    c2w = torch.tensor(frame["transform_matrix"], dtype=torch.float32, device=device)

    axis_flip = torch.eye(4, dtype=torch.float32, device=device)
    axis_flip[1, 1] = -1.0
    axis_flip[2, 2] = -1.0
    c2w_fixed = c2w @ axis_flip

    return build_minicam_from_c2w(c2w_fixed, w, h, fovx, fovy, reference_cam, frame.get("timestep_index", None))


__all__ = [
    "MiniCam",
    "GRAPHICS_UTILS_SHA256",
    "build_minicam_from_c2w",
    "build_minicam_from_transforms_frame",
    "focal2fov",
    "getProjectionMatrix",
    "install_minicam",
    "pick_reference_scene_camera",
]
