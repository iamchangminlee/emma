"""Qualified canonical-MVC per-Gaussian score projection."""

from __future__ import annotations

import math
import types

import torch
import torch.nn.functional as F

try:
    from diff_gaussian_rasterization import (
        GaussianRasterizationSettings,
        GaussianRasterizer,
    )
except ImportError:  # Imported only for non-scientific CPU unit inspection.
    GaussianRasterizationSettings = None
    GaussianRasterizer = None


def render_precomputed_color_tensor(gaussians, cam, colors_precomp, background, pipe):
    screenspace_points = torch.zeros_like(
        gaussians.get_xyz,
        dtype=gaussians.get_xyz.dtype,
        requires_grad=True,
        device=gaussians.get_xyz.device,
    )
    raster_settings = GaussianRasterizationSettings(
        image_height=int(cam.image_height),
        image_width=int(cam.image_width),
        tanfovx=math.tan(cam.FoVx * 0.5),
        tanfovy=math.tan(cam.FoVy * 0.5),
        bg=background,
        scale_modifier=1.0,
        viewmatrix=cam.world_view_transform.cuda(),
        projmatrix=cam.full_proj_transform.cuda(),
        sh_degree=gaussians.active_sh_degree,
        campos=cam.camera_center.cuda(),
        prefiltered=False,
        debug=bool(getattr(pipe, "debug", False)),
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    cov3d = None
    scales = None
    rotations = None
    if getattr(pipe, "compute_cov3D_python", False):
        cov3d = gaussians.get_covariance(1.0)
    else:
        scales = gaussians.get_scaling
        rotations = gaussians.get_rotation

    rendered, _radii, _depth, _ids, _alpha_t = rasterizer(
        means3D=gaussians.get_xyz,
        means2D=screenspace_points,
        shs=None,
        colors_precomp=colors_precomp,
        opacities=gaussians.get_opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3d,
    )
    return rendered


@torch.no_grad()
def canonical_mvc_project_gaussian_scores(gaussians, cam, scores, target_hw, args, pipe=None, prefix="canonical_mvc_mesh_rgb_mask"):
    if scores is None:
        return None
    values = scores.to(device=gaussians.get_xyz.device, dtype=gaussians.get_xyz.dtype).view(-1, 1)
    colors = values.expand(-1, 3).contiguous()
    black = torch.zeros((3,), device=gaussians.get_xyz.device, dtype=gaussians.get_xyz.dtype)
    if pipe is None:
        pipe = types.SimpleNamespace(debug=False, compute_cov3D_python=False)
    rendered = render_precomputed_color_tensor(gaussians, cam, colors, black, pipe).clamp(0.0, 1.0)
    mask = rendered.mean(dim=0, keepdim=True)
    k = int(getattr(args, f"{prefix}_dilate", 0))
    if k > 1:
        if k % 2 == 0:
            k += 1
        mask = F.max_pool2d(mask.unsqueeze(0), kernel_size=k, stride=1, padding=k // 2).squeeze(0)
        mask = mask[..., : target_hw[0], : target_hw[1]].clamp(0.0, 1.0)
    k = int(getattr(args, f"{prefix}_smooth", 0))
    if k > 1:
        if k % 2 == 0:
            k += 1
        mask = F.avg_pool2d(mask.unsqueeze(0), kernel_size=k, stride=1, padding=k // 2).squeeze(0)
        mask = mask[..., : target_hw[0], : target_hw[1]].clamp(0.0, 1.0)
    power = float(getattr(args, f"{prefix}_power", 1.0))
    if power != 1.0:
        mask = mask.clamp_min(1e-8).pow(power)
    floor = float(getattr(args, f"{prefix}_floor", 0.0))
    if floor > 0.0:
        mask = (floor + (1.0 - floor) * mask).clamp(0.0, 1.0)
    if mask.shape[-2:] != target_hw:
        mask = F.interpolate(mask.unsqueeze(0), size=target_hw, mode="bilinear", align_corners=False).squeeze(0).clamp(0.0, 1.0)
    return mask


__all__ = ["canonical_mvc_project_gaussian_scores"]
