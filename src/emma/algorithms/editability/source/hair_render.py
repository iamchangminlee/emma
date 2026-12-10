"""Source-hair camera projection and bound-mesh alpha helpers.

The detached scientific stage owns the concrete Torch modules used by the
GaussianAvatar runtime.  :func:`install_source_hair_render_primitives` binds
those objects before exposing these two readable implementations to the
stage. This keeps dependency identity explicit without a runtime verifier
graph.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
import torch.nn.functional as F


class SourceHairRenderPrimitivesError(RuntimeError):
    """Raised when the renderer helpers cannot be installed exactly."""


@torch.no_grad()
def project_gaussian_centers_to_pixels(gaussians, cam):
    """Project Gaussian centers to image pixel coordinates using MiniCam full projection."""
    xyz = gaussians.get_xyz.detach()
    device = xyz.device
    n = xyz.shape[0]

    ones = torch.ones((n, 1), dtype=xyz.dtype, device=device)
    pts_h = torch.cat([xyz, ones], dim=1)

    full_proj = cam.full_proj_transform.to(device=device, dtype=xyz.dtype)
    clip = pts_h @ full_proj

    w_clip = clip[:, 3].clamp(min=1e-8)
    ndc = clip[:, :3] / w_clip[:, None]

    width = int(getattr(cam, "image_width", None) or getattr(cam, "width"))
    height = int(getattr(cam, "image_height", None) or getattr(cam, "height"))

    u = (ndc[:, 0] * 0.5 + 0.5) * float(width - 1)
    v = (ndc[:, 1] * 0.5 + 0.5) * float(height - 1)

    valid = (clip[:, 3] > 1e-6) & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
    return u, v, valid, width, height


@torch.no_grad()
def render_current_bound_mesh_alpha(mesh_renderer, gaussians, cam, ref=None):
    if mesh_renderer is None or gaussians.binding is None:
        return None
    out_dict = mesh_renderer.render_from_camera(gaussians.verts, gaussians.faces, cam)
    rgba_mesh = out_dict["rgba"].squeeze(0).permute(2, 0, 1)
    alpha_mesh = rgba_mesh[3:].clamp(0, 1)
    if ref is not None:
        alpha_mesh = alpha_mesh.to(device=ref.device, dtype=ref.dtype)
        if alpha_mesh.shape[-2:] != ref.shape[-2:]:
            alpha_mesh = F.interpolate(
                alpha_mesh.unsqueeze(0),
                size=ref.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).clamp(0, 1)
    return alpha_mesh


def install_source_hair_render_primitives(detached: ModuleType) -> None:
    """Install the helpers into a detached source-hair stage.

    ``detached`` is the staged external script loaded by the map backend.  Its
    Torch objects must be reused so extension-backed tensor types remain
    identical to the scientific runtime that owns the Gaussian renderer.
    """

    global torch, F
    torch = detached.torch
    F = detached.F

    for name in (
        "project_gaussian_centers_to_pixels",
        "render_current_bound_mesh_alpha",
    ):
        function = globals()[name]
        namespace = inspect.unwrap(function).__globals__
        referenced = set(inspect.unwrap(function).__code__.co_names)
        if "torch" in referenced and namespace.get("torch") is not detached.torch:
            raise SourceHairRenderPrimitivesError(
                f"Torch dependency mismatch: {name}"
            )
        if "F" in referenced and namespace.get("F") is not detached.F:
            raise SourceHairRenderPrimitivesError(
                f"functional dependency mismatch: {name}"
            )
        setattr(detached, name, function)
        if getattr(detached, name) is not function:
            raise SourceHairRenderPrimitivesError(
                f"function identity mismatch: {name}"
            )


def source_label_rgb_hair(material_dir: Path, n: int) -> np.ndarray:
    fine = np.load(material_dir / 'gaussian_fine_flame_label.npy').reshape(-1).astype(np.int64)
    rgb = np.load(material_dir / 'gaussian_dc_rgb.npy').reshape(-1, 3).astype(np.float32)
    out = np.zeros((n,), dtype=bool)
    m = min(n, fine.shape[0], rgb.shape[0])
    lum = 0.299 * rgb[:m, 0] + 0.587 * rgb[:m, 1] + 0.114 * rgb[:m, 2]
    sat = (rgb[:m].max(1) - rgb[:m].min(1)) / np.maximum(rgb[:m].max(1), 1e-6)
    out[:m] = (fine[:m] == 18) & (lum < 0.38) & ((sat > 0.12) | (lum < 0.30))
    return out


def source_hair_candidate(material_dir: Path, n: int) -> np.ndarray:
    fine = np.load(material_dir / 'gaussian_fine_flame_label.npy').reshape(-1).astype(np.int64)
    material = np.load(material_dir / 'gaussian_material_label.npy').reshape(-1).astype(np.int64)
    out = np.zeros((n,), dtype=bool)
    m = min(n, fine.shape[0], material.shape[0])
    # Fine 18 is FLAME scalp, fine 19 is FLAME hair when present, and
    # material 3 is the appearance-derived hair_like class. This is only a
    # broad source-side candidate pool; precision below decides core/boundary/spill.
    out[:m] = (fine[:m] == 18) | (fine[:m] == 19) | (material[:m] == 3)
    return out
