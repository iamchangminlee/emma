"""Project the target mesh and measure Gaussian contributions on its visible surface."""

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def render_target_mesh(renderer, textured_mesh, gaussians, camera):
    import nvdiffrast.torch as dr
    from optimization_full_gs_confidence_canonical_mvc import CanonicalMVCTexturedMesh

    vertices = gaussians.verts
    if vertices.ndim == 3:
        vertices = vertices[0]
    mesh = CanonicalMVCTexturedMesh(
        v=vertices,
        f=textured_mesh.f,
        vt=textured_mesh.vt,
        ft=textured_mesh.ft,
        albedo=textured_mesh.albedo,
    ).auto_normal()
    height, width = int(camera.image_height), int(camera.image_width)
    render_height = max(8, (height // 8) * 8)
    render_width = max(8, (width // 8) * 8)
    mvp = camera.full_proj_transform.T[None].to(device=vertices.device, dtype=torch.float32)
    v_homo = F.pad(
        vertices.to(dtype=torch.float32), pad=(0, 1), mode="constant", value=1.0
    )[None, ...]
    v_clip = torch.bmm(v_homo, mvp.transpose(1, 2)).float()
    faces = mesh.f.int()
    rast, rast_db = dr.rasterize(renderer.glctx, v_clip, faces, (render_height, render_width))
    hard_foreground = rast[..., 3:] > 0

    depth_attr = v_clip[..., 2:3] / v_clip[..., 3:4].clamp_min(1e-8)
    depth_ndc, _ = dr.interpolate(depth_attr.float(), rast, faces)
    depth_ndc = torch.where(hard_foreground, depth_ndc, torch.zeros_like(depth_ndc))

    texc, texc_db = dr.interpolate(
        mesh.vt[None, ...].float(),
        rast,
        mesh.ft.int(),
        rast_db=rast_db,
        diff_attrs="all",
    )
    color = dr.texture(
        mesh.albedo[None, ...].float(),
        texc,
        uv_da=texc_db,
        filter_mode="linear",
    ).clamp(0.0, 1.0)
    color = torch.where(hard_foreground, color, torch.zeros_like(color))
    alpha = hard_foreground.float()
    color = dr.antialias(color, rast, v_clip, faces).clamp(0.0, 1.0)
    alpha = dr.antialias(alpha, rast, v_clip, faces).clamp(0.0, 1.0)
    rgb_small = (
        color[0].permute(2, 0, 1)
        + (1.0 - alpha[0].permute(2, 0, 1))
    ).clamp(0.0, 1.0)
    alpha_small = alpha[0].permute(2, 0, 1)
    depth_small = depth_ndc[0].permute(2, 0, 1)
    face_small = rast[..., 3].unsqueeze(1)
    target_size = (height, width)
    rgb = F.interpolate(
        rgb_small[None], size=target_size, mode="bilinear", align_corners=False
    )[0].clamp(0.0, 1.0)
    alpha = F.interpolate(
        alpha_small[None], size=target_size, mode="bilinear", align_corners=False
    )[0].clamp(0.0, 1.0)
    depth_ndc = F.interpolate(
        depth_small[None], size=target_size, mode="nearest"
    )[0]
    face_id = F.interpolate(
        face_small, size=target_size, mode="nearest"
    )[0, 0].long() - 1
    return rgb, alpha, depth_ndc, face_id


def ndc_to_camera_depth(depth_ndc: torch.Tensor, camera) -> torch.Tensor:
    znear = float(camera.znear)
    zfar = float(camera.zfar)
    a = zfar / (zfar - znear)
    b = zfar * znear / (zfar - znear)
    denominator = (a - depth_ndc).clamp_min(1e-8)
    return b / denominator


def sample_at_centers(
    image: torch.Tensor, u: torch.Tensor, v: torch.Tensor, width: int, height: int, mode="bilinear"
):
    grid_x = 2.0 * u / max(float(width - 1), 1.0) - 1.0
    grid_y = 2.0 * v / max(float(height - 1), 1.0) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).view(1, 1, -1, 2)
    sampled = F.grid_sample(
        image.unsqueeze(0),
        grid,
        mode=mode,
        padding_mode="zeros",
        align_corners=True,
    )
    return sampled[0, :, 0, :].T


def classify_gaussian_centers(gaussians, camera, mesh_depth, mesh_alpha, surface_band):
    from optimization_full_gs_confidence_canonical_mvc import project_gaussian_centers_to_pixels_camera_depth

    u, v, depth, valid, width, height = project_gaussian_centers_to_pixels_camera_depth(
        gaussians, camera
    )
    sampled_depth = sample_at_centers(mesh_depth, u, v, width, height, mode="nearest")[:, 0]
    sampled_alpha = sample_at_centers(mesh_alpha, u, v, width, height, mode="nearest")[:, 0]
    on_mesh = valid & (sampled_alpha >= 0.5)
    delta = depth - sampled_depth
    surface = on_mesh & (delta.abs() <= surface_band)
    return surface


def erode(mask: torch.Tensor, margin: int) -> torch.Tensor:
    if margin <= 0:
        return mask
    near_background = F.max_pool2d(
        (~mask).float()[None, None],
        kernel_size=2 * margin + 1,
        stride=1,
        padding=margin,
    )[0, 0] > 0
    return mask & ~near_background


def depth_discontinuity_mask(
    mesh_depth: torch.Tensor,
    foreground: torch.Tensor,
    max_local_range: float,
) -> torch.Tensor:
    """Mark interior pixels whose 3x3 target depth is not locally single-surface."""
    depth = mesh_depth[0]
    local_max = F.max_pool2d(depth[None, None], 3, 1, 1)[0, 0]
    local_min = -F.max_pool2d((-depth)[None, None], 3, 1, 1)[0, 0]
    local_range = local_max - local_min
    full_neighborhood = erode(foreground, 1)
    return foreground & (~full_neighborhood | (local_range > max_local_range))


def detach_fixed_pose(gaussians) -> None:
    for name in (
        "face_center",
        "face_scaling",
        "face_orien_mat",
        "face_orien_quat",
        "verts",
        "verts_cano",
    ):
        value = getattr(gaussians, name, None)
        if isinstance(value, torch.Tensor):
            setattr(gaussians, name, value.detach())


def render_contribution_alpha(gaussians, camera, group: torch.Tensor, pipe) -> torch.Tensor:
    from optimization_full_gs_confidence_canonical_mvc import render_precomputed_color_tensor

    colors = group.to(device=gaussians.get_xyz.device, dtype=gaussians.get_xyz.dtype)
    colors = colors[:, None].expand(-1, 3)
    black = torch.zeros(3, device=colors.device, dtype=colors.dtype)
    return render_precomputed_color_tensor(gaussians, camera, colors, black, pipe).mean(
        dim=0, keepdim=True
    ).clamp(0.0, 1.0)


def load_uv_mask_albedo(path: str, device: torch.device) -> torch.Tensor:
    """Load a UV mask with the same V convention as the textured OBJ loader."""
    mask = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    mask = mask[::-1].copy()
    return (
        torch.from_numpy(mask)
        .to(device=device)
        .unsqueeze(-1)
        .repeat(1, 1, 3)
        .contiguous()
    )


def contributor_mass(gaussians, camera, pipe, problem_mask):
    """Accumulate each Gaussian's T * alpha over under-covered pixels."""
    from optimization_full_gs_confidence_canonical_mvc import render_precomputed_color_tensor

    probe = torch.zeros_like(gaussians.get_xyz, requires_grad=True)
    black = probe.new_zeros(3)
    rendered = render_precomputed_color_tensor(gaussians, camera, probe, black, pipe)
    mask = problem_mask.to(device=probe.device, dtype=probe.dtype).unsqueeze(0)
    mass_rgb, = torch.autograd.grad((rendered * mask).sum(), probe)
    mass = torch.nan_to_num(mass_rgb.mean(dim=1), nan=0.0, posinf=0.0, neginf=0.0)
    return mass.clamp_min(0.0)
