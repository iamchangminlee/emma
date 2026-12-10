"""Qualified canonical-MVC textured-mesh render boundary v1."""

from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F

from emma.algorithms.morphing.objectives.multiview.mesh_loader import (
    CanonicalMVCTexturedMesh,
)


@torch.no_grad()
def canonical_mvc_render_textured_mesh_ga_current(textured_renderer, render_mesh, render_v, cam, bg_white=True):
    if render_mesh.vt is None or render_mesh.ft is None or render_mesh.albedo is None:
        return None
    import nvdiffrast.torch as dr

    device = render_v.device
    dtype = render_v.dtype
    faces = render_mesh.f.int()
    h, w = int(cam.image_height), int(cam.image_width)

    full_proj_transform = cam.full_proj_transform.clone().to(device=device, dtype=torch.float32)
    full_proj_transform[:, 1] = -full_proj_transform[:, 1]
    full_proj_transform[:, 2] = -full_proj_transform[:, 2]
    full_proj = full_proj_transform.T[None, ...]

    v_homo = F.pad(render_v.to(device=device, dtype=torch.float32), pad=(0, 1), mode="constant", value=1.0)[None, ...]
    verts_clip = torch.bmm(v_homo, full_proj.transpose(-1, -2)).float()
    image_size = (h, w)

    try:
        rast_out, rast_db = dr.rasterize(textured_renderer.glctx, verts_clip, faces, image_size)
    except Exception:
        image_size_8 = (image_size[0] // 8 * 8, image_size[1] // 8 * 8)
        rast_8, _rast_db_8 = dr.rasterize(textured_renderer.glctx, verts_clip, faces, image_size_8)
        rast_out = F.interpolate(
            rast_8.permute(0, 3, 1, 2),
            size=image_size,
            mode="bilinear",
            align_corners=False,
        ).permute(0, 2, 3, 1)
        rast_db = None

    fg_mask = torch.clamp(rast_out[..., -1:], 0, 1).bool()
    alpha = fg_mask.float()
    vt = render_mesh.vt[None, ...].to(device=device, dtype=torch.float32)
    ft = render_mesh.ft.int()
    if rast_db is not None:
        texc, texc_db = dr.interpolate(vt, rast_out, ft, rast_db=rast_db, diff_attrs="all")
        color = dr.texture(
            render_mesh.albedo[None, ...].to(device=device, dtype=torch.float32),
            texc,
            uv_da=texc_db,
            filter_mode="linear",
        ).clamp(0.0, 1.0)
    else:
        texc, _ = dr.interpolate(vt, rast_out, ft)
        color = dr.texture(
            render_mesh.albedo[None, ...].to(device=device, dtype=torch.float32),
            texc,
            filter_mode="linear",
        ).clamp(0.0, 1.0)
    color = torch.where(fg_mask, color, torch.zeros_like(color))
    rgba = torch.cat([color, alpha], dim=-1)
    bg = torch.tensor([1.0, 1.0, 1.0, 0.0] if bg_white else [0.0, 0.0, 0.0, 0.0], device=device, dtype=rgba.dtype)
    rgba_bg = bg.view(1, 1, 1, 4).expand_as(rgba).flip(1)
    rgba = torch.where(fg_mask, rgba, rgba_bg)
    rgba_aa = dr.antialias(rgba, rast_out, verts_clip, faces).flip(1).clamp(0.0, 1.0)
    rgb = rgba_aa[..., :3].permute(0, 3, 1, 2).to(dtype=dtype)
    alpha = rgba_aa[..., 3:].permute(0, 3, 1, 2).to(dtype=dtype)
    return {"rgb": rgb[0], "alpha": alpha[0]}


@torch.no_grad()
def canonical_mvc_render_textured_mesh(
    textured_renderer,
    textured_mesh,
    gaussians,
    cam,
    bg_white=True,
    spp=1,
    use_obj_vertices=False,
    camera_mode="current",
    vhap_camera_npz="",
    vhap_reference_npz="",
    vhap_transform_json="",
    vhap_transform_frame_index=0,
    crop_mode="topleft",
    screen_scale=1.0,
    screen_tx=0.0,
    screen_ty=0.0,
):
    if textured_renderer is None or textured_mesh is None:
        return None
    if use_obj_vertices:
        render_v = textured_mesh.v
        render_mesh = textured_mesh
    else:
        render_v = gaussians.verts
        if render_v.ndim == 3:
            render_v = render_v[0]
        if tuple(render_v.shape) != tuple(textured_mesh.v.shape):
            raise ValueError(
                f'Textured mesh vertex mismatch: deformed={tuple(render_v.shape)} '
                f'textured={tuple(textured_mesh.v.shape)}'
            )
        render_mesh = CanonicalMVCTexturedMesh(
            v=render_v,
            f=textured_mesh.f,
            vt=textured_mesh.vt,
            ft=textured_mesh.ft,
            albedo=textured_mesh.albedo,
        ).auto_normal()

    h, w = int(cam.image_height), int(cam.image_width)
    render_h = ((h + 7) // 8) * 8
    render_w = ((w + 7) // 8) * 8

    def _vhap_projection(npz_path):
        data = np.load(npz_path)
        focal = float(np.asarray(data["focal_length"]).reshape(-1)[0])
        fx = fy = focal * float(max(h, w))
        cx = 0.5 * float(w)
        cy = 0.5 * float(h)
        near, far = 0.1, 10.0
        proj = torch.zeros((4, 4), device=render_v.device, dtype=torch.float32)
        # Match the padded nvdiffrast render size, then crop back to the camera size.
        # This reproduces VHAP tracker image_grid silhouettes with GA local_renderer.
        proj[0, 0] = 2.0 * fx / float(render_w)
        proj[1, 1] = 2.0 * fy / float(render_h)
        proj[0, 2] = (float(render_w) - 2.0 * cx) / float(render_w)
        proj[1, 2] = (float(render_h) - 2.0 * cy) / float(render_h)
        proj[2, 2] = -(far + near) / (far - near)
        proj[2, 3] = -2.0 * far * near / (far - near)
        proj[3, 2] = -1.0
        return proj

    def _axis_angle_to_matrix_np(vec):
        vec = np.asarray(vec, dtype=np.float32).reshape(3)
        theta = float(np.linalg.norm(vec))
        if theta < 1e-8:
            return np.eye(3, dtype=np.float32)
        axis = vec / theta
        x, y, z = axis
        K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float32)
        return (np.eye(3, dtype=np.float32) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)).astype(np.float32)

    def _vhap_global_transform_np(npz_path):
        data = np.load(npz_path)
        rot = np.asarray(data.get("rotation", np.zeros((1, 3), dtype=np.float32))).reshape(-1, 3)[0]
        trans = np.asarray(data.get("translation", np.zeros((1, 3), dtype=np.float32))).reshape(-1, 3)[0]
        mat = np.eye(4, dtype=np.float32)
        mat[:3, :3] = _axis_angle_to_matrix_np(rot)
        mat[:3, 3] = trans.astype(np.float32)
        return mat

    def _vhap_nerf_json_mvp(json_path, frame_index):
        with open(json_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        frames = meta.get('frames', [])
        if not frames:
            raise ValueError(f'VHAP NeRF transform JSON has no frames: {json_path}')
        idx = int(frame_index)
        idx = max(0, min(idx, len(frames) - 1))
        frame = frames[idx]
        fx = float(frame.get('fl_x', meta.get('fl_x')))
        fy = float(frame.get('fl_y', meta.get('fl_y')))
        cx = float(frame.get('cx', meta.get('cx')))
        cy = float(frame.get('cy', meta.get('cy')))
        near, far = 0.1, 10.0
        proj = torch.zeros((4, 4), device=render_v.device, dtype=torch.float32)
        # Match the padded nvdiffrast image size, then crop back to cam.image_height/width.
        proj[0, 0] = 2.0 * fx / float(render_w)
        proj[1, 1] = 2.0 * fy / float(render_h)
        proj[0, 2] = (float(render_w) - 2.0 * cx) / float(render_w)
        proj[1, 2] = (float(render_h) - 2.0 * cy) / float(render_h)
        proj[2, 2] = -(far + near) / (far - near)
        proj[2, 3] = -2.0 * far * near / (far - near)
        proj[3, 2] = -1.0
        c2w = np.asarray(frame['transform_matrix'], dtype=np.float32)
        view = torch.tensor(np.linalg.inv(c2w), device=render_v.device, dtype=torch.float32)
        return proj @ view

    camera_mode = str(camera_mode)
    if camera_mode == "ga_current_textured":
        return canonical_mvc_render_textured_mesh_ga_current(
            textured_renderer,
            render_mesh,
            render_v,
            cam,
            bg_white=bg_white,
        )
    if camera_mode == "vhap_nerf_json":
        if not vhap_transform_json:
            raise ValueError("--canonical_mvc_textured_mesh_vhap_transform_json is required for camera_mode=vhap_nerf_json")
        mvp = _vhap_nerf_json_mvp(vhap_transform_json, vhap_transform_frame_index)[None, ...]
    elif camera_mode in ("vhap_local", "vhap_tracker", "vhap_relative"):
        if not vhap_camera_npz:
            raise ValueError("--canonical_mvc_textured_mesh_vhap_camera_npz is required for VHAP tracker camera modes")
        proj = _vhap_projection(vhap_camera_npz)
        view = torch.eye(4, device=render_v.device, dtype=torch.float32)
        view[2, 3] = -1.0
        if camera_mode == "vhap_relative":
            if not vhap_reference_npz:
                raise ValueError("--canonical_mvc_textured_mesh_vhap_reference_npz is required for camera_mode=vhap_relative")
            cur = _vhap_global_transform_np(vhap_camera_npz)
            ref = _vhap_global_transform_np(vhap_reference_npz)
            rel = torch.tensor(cur @ np.linalg.inv(ref), device=render_v.device, dtype=torch.float32)
            view = view @ rel
        mvp = (proj @ view)[None, ...]
    else:
        # MiniCam built from final-cams already applies the NeRF/OpenGL axis flip.
        # Applying another Y/Z flip here mirrors the textured mesh RGB teacher.
        full_proj_transform = cam.full_proj_transform.clone()
        if camera_mode == "mesh_renderer_yzflip":
            full_proj_transform[:, 1] = -full_proj_transform[:, 1]
            full_proj_transform[:, 2] = -full_proj_transform[:, 2]
        mvp = full_proj_transform.T[None, ...].to(device=render_v.device, dtype=torch.float32)

    bg = torch.tensor([1.0, 1.0, 1.0] if bg_white else [0.0, 0.0, 0.0], device=render_v.device)
    pkg = textured_renderer(
        render_mesh,
        mvp,
        h=render_h,
        w=render_w,
        spp=spp,
        bg_color=bg,
        shading_mode='albedo',
    )
    crop_mode = str(crop_mode)
    if crop_mode == "center":
        y0 = max(0, (render_h - h) // 2)
        x0 = max(0, (render_w - w) // 2)
    elif crop_mode == "bottomright":
        y0 = max(0, render_h - h)
        x0 = max(0, render_w - w)
    else:
        y0 = 0
        x0 = 0
    rgb = pkg['image'][:, y0:y0 + h, x0:x0 + w].permute(0, 3, 1, 2).clamp(0.0, 1.0)
    alpha = pkg['alpha'][:, y0:y0 + h, x0:x0 + w].permute(0, 3, 1, 2).clamp(0.0, 1.0)
    if camera_mode in ("vhap_local", "vhap_tracker", "vhap_relative", "vhap_nerf_json"):
        rgb = torch.flip(rgb, dims=[2])
        alpha = torch.flip(alpha, dims=[2])
    screen_scale = float(screen_scale)
    screen_tx = float(screen_tx)
    screen_ty = float(screen_ty)
    if abs(screen_scale - 1.0) > 1e-6 or abs(screen_tx) > 1e-6 or abs(screen_ty) > 1e-6:
        theta = torch.zeros((1, 2, 3), device=rgb.device, dtype=rgb.dtype)
        theta[0, 0, 0] = 1.0 / max(screen_scale, 1e-6)
        theta[0, 1, 1] = 1.0 / max(screen_scale, 1e-6)
        theta[0, 0, 2] = -screen_tx / max(screen_scale, 1e-6)
        theta[0, 1, 2] = -screen_ty / max(screen_scale, 1e-6)
        grid = F.affine_grid(theta, rgb.shape, align_corners=False)
        rgb = F.grid_sample(rgb, grid, mode='bilinear', padding_mode='zeros', align_corners=False).clamp(0.0, 1.0)
        alpha = F.grid_sample(alpha, grid, mode='bilinear', padding_mode='zeros', align_corners=False).clamp(0.0, 1.0)
        bg = torch.tensor([1.0, 1.0, 1.0] if bg_white else [0.0, 0.0, 0.0], device=rgb.device, dtype=rgb.dtype).view(1, 3, 1, 1)
        rgb = rgb * alpha + bg * (1.0 - alpha)
    return {'rgb': rgb[0], 'alpha': alpha[0]}


__all__ = [
    "canonical_mvc_render_textured_mesh",
    "canonical_mvc_render_textured_mesh_ga_current",
]
