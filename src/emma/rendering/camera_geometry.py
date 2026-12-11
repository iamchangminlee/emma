"""Build calibrated cameras for novel views of an animated avatar."""

from __future__ import annotations

import torch

from emma.external.gaussian_avatar import gaussian_avatar_module


MiniCam = gaussian_avatar_module("scene.cameras").MiniCam
getProjectionMatrix = gaussian_avatar_module("utils.graphics_utils").getProjectionMatrix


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
