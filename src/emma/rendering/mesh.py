"""Differentiable FLAME rendering in the calibrated GaussianAvatar cameras."""

from functools import cached_property

import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F
from optimization_full_gs_confidence_canonical_mvc import CanonicalMVCTexturedMesh


class MeshProjection:
    """Rasterize once for a fixed mesh and camera. Textures can still change at each step."""

    def __init__(self, context, mesh, vertices, camera):
        self.mesh = mesh
        self.vertices = vertices.reshape(-1, 3)
        if self.vertices.shape != mesh.v.shape:
            raise ValueError(f"Deformed mesh {self.vertices.shape} does not match template {mesh.v.shape}")
        if mesh.vt is None or mesh.ft is None:
            raise ValueError("Textured FLAME mesh requires UV coordinates and indices")
        # Pad to multiples of eight and crop the top left to preserve the principal point.
        self.h, self.w = int(camera.image_height), int(camera.image_width)
        size = ((self.h + 7) // 8 * 8, (self.w + 7) // 8 * 8)
        projection = camera.full_proj_transform.to(device=vertices.device, dtype=torch.float32)
        self.clip = torch.bmm(F.pad(self.vertices, (0, 1), value=1.0)[None], projection[None]).float()
        self.rast, self.db = dr.rasterize(context, self.clip, mesh.f, size)
        self.visible = self.rast[..., 3:] > 0

    def antialias(self, image):
        result = dr.antialias(image, self.rast, self.clip, self.mesh.f)
        return result[0, :self.h, :self.w].permute(2, 0, 1)

    @cached_property
    def alpha(self):
        return self.antialias(self.visible.float()).clamp(0, 1)

    @cached_property
    def uv(self):
        return dr.interpolate(self.mesh.vt[None], self.rast, self.mesh.ft, rast_db=self.db, diff_attrs="all")

    def rgb(self, texture):
        if texture is None:
            raise ValueError("Missing FLAME texture")
        uv, uv_da = self.uv
        color = dr.texture(texture[None], uv, uv_da=uv_da, filter_mode="linear")
        color = self.antialias(torch.where(self.visible, color, 0)).clamp(0, 1)
        return (color * self.alpha + (1 - self.alpha)).clamp(0, 1)

    def normals_and_depth(self):
        surface = CanonicalMVCTexturedMesh(self.vertices, self.mesh.f).auto_normal()
        normal, _ = dr.interpolate(surface.vn[None].float(), self.rast, self.mesh.f)
        normal = self.antialias((normal + 1) / 2).clamp(0, 1)
        z = self.clip[..., 2:3] / self.clip[..., 3:4].clamp_min(1e-8)
        depth, _ = dr.interpolate(z, self.rast, self.mesh.f)
        return (normal * self.alpha + (1 - self.alpha)).clamp(0, 1), self.antialias(torch.where(self.visible, depth, 0))
