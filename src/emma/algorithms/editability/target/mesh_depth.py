"""CPU mesh-depth camera and rasterization cluster."""

from __future__ import annotations

import inspect
import math

import numpy as np
import torch


class MapMeshDepthRasterError(RuntimeError):
    """Raised when the mesh-depth helpers cannot be installed exactly."""


@torch.no_grad()
def get_c2w_from_wv(world_view_transform: torch.Tensor):
    view = world_view_transform.transpose(0, 1).contiguous()
    return torch.inverse(view)


@torch.no_grad()
def cpu_camera_from_minicam(cam):
    width = int(getattr(cam, "image_width", None) or getattr(cam, "width"))
    height = int(getattr(cam, "image_height", None) or getattr(cam, "height"))
    fovx = float(getattr(cam, "FoVx", None) or getattr(cam, "fovx"))
    fovy = float(getattr(cam, "FoVy", None) or getattr(cam, "fovy"))
    c2w = get_c2w_from_wv(cam.world_view_transform).detach().cpu().numpy().astype(np.float64)
    return {
        "c2w": c2w,
        "w": width,
        "h": height,
        "fx": width / (2.0 * math.tan(fovx * 0.5)),
        "fy": height / (2.0 * math.tan(fovy * 0.5)),
        "cx": 0.5 * width,
        "cy": 0.5 * height,
    }


def project_vertices_cpu(verts, cam):
    c2w = cam["c2w"]
    center = c2w[:3, 3]
    rot = c2w[:3, :3]
    cam_pts = (verts - center[None, :]) @ rot
    z = cam_pts[:, 2]
    inv_z = 1.0 / np.maximum(z, 1e-8)
    u = float(cam["fx"]) * cam_pts[:, 0] * inv_z + float(cam["cx"])
    v = float(cam["fy"]) * cam_pts[:, 1] * inv_z + float(cam["cy"])
    return u.astype(np.float32), v.astype(np.float32), z.astype(np.float32)


def rasterize_mesh_depth_cpu(verts, faces, cam, near=1e-6):
    height = int(cam["h"])
    width = int(cam["w"])
    u, v, z = project_vertices_cpu(verts, cam)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    eps = 1e-4

    for tri in faces:
        z_tri = z[tri]
        if np.any(z_tri <= near):
            continue
        x0f, x1f = float(np.min(u[tri])), float(np.max(u[tri]))
        y0f, y1f = float(np.min(v[tri])), float(np.max(v[tri]))
        x0 = max(int(np.floor(x0f)), 0)
        x1 = min(int(np.ceil(x1f)), width - 1)
        y0 = max(int(np.floor(y0f)), 0)
        y1 = min(int(np.ceil(y1f)), height - 1)
        if x1 < x0 or y1 < y0:
            continue

        xa, xb, xc = u[tri]
        ya, yb, yc = v[tri]
        denom = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        if abs(float(denom)) < 1e-12:
            continue

        xs = np.arange(x0, x1 + 1, dtype=np.float32) + 0.5
        ys = np.arange(y0, y1 + 1, dtype=np.float32) + 0.5
        grid_x, grid_y = np.meshgrid(xs, ys)
        wa = ((yb - yc) * (grid_x - xc) + (xc - xb) * (grid_y - yc)) / denom
        wb = ((yc - ya) * (grid_x - xc) + (xa - xc) * (grid_y - yc)) / denom
        wc = 1.0 - wa - wb
        inside = (wa >= -eps) & (wb >= -eps) & (wc >= -eps)
        if not inside.any():
            continue

        depth = wa * z_tri[0] + wb * z_tri[1] + wc * z_tri[2]
        patch = zbuf[y0 : y1 + 1, x0 : x1 + 1]
        update = inside & (depth > near) & (depth < patch)
        if not update.any():
            continue
        patch[update] = depth[update]

    return zbuf


def install_mesh_depth_raster(detached) -> None:
    """Install the camera and depth helpers into a detached mesh stage."""

    global math, np, torch
    reference_globals = inspect.unwrap(
        detached.cpu_camera_from_minicam
    ).__globals__
    # Some scientific-runtime revisions re-export this helper from another
    # module, so its global namespace need not own all three modules.  The
    # native implementation already imports the same process-wide modules;
    # only adopt an explicitly supplied reference binding when one exists.
    math = reference_globals.get("math", math)
    np = reference_globals.get("np", np)
    torch = reference_globals.get("torch", torch)

    camera_globals = inspect.unwrap(cpu_camera_from_minicam).__globals__
    raster_globals = inspect.unwrap(rasterize_mesh_depth_cpu).__globals__
    if camera_globals["get_c2w_from_wv"] is not get_c2w_from_wv:
        raise MapMeshDepthRasterError("camera helper identity mismatch")
    if raster_globals["project_vertices_cpu"] is not project_vertices_cpu:
        raise MapMeshDepthRasterError("raster helper identity mismatch")

    reference_globals["get_c2w_from_wv"] = get_c2w_from_wv
    reference_globals["project_vertices_cpu"] = project_vertices_cpu
    detached.cpu_camera_from_minicam = cpu_camera_from_minicam
    detached.rasterize_mesh_depth_cpu = rasterize_mesh_depth_cpu
    if detached.cpu_camera_from_minicam is not cpu_camera_from_minicam:
        raise MapMeshDepthRasterError("camera function identity mismatch")
    if detached.rasterize_mesh_depth_cpu is not rasterize_mesh_depth_cpu:
        raise MapMeshDepthRasterError("raster function identity mismatch")


__all__ = [
    "MapMeshDepthRasterError",
    "cpu_camera_from_minicam",
    "get_c2w_from_wv",
    "project_vertices_cpu",
    "rasterize_mesh_depth_cpu",
    "install_mesh_depth_raster",
]
