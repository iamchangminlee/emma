"""Qualified canonical-MVC textured-mesh loading boundary v1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


class CanonicalMVCTexturedMesh:
    def __init__(self, v, f, vt=None, ft=None, albedo=None):
        self.v = v
        self.f = f
        self.vt = vt
        self.ft = ft
        self.albedo = albedo
        self.vn = None
        self.vc = None

    def auto_normal(self):
        i0 = self.f[:, 0].long()
        i1 = self.f[:, 1].long()
        i2 = self.f[:, 2].long()
        v0 = self.v[i0]
        v1 = self.v[i1]
        v2 = self.v[i2]
        face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)
        normals = torch.zeros_like(self.v)
        normals.index_add_(0, i0, face_normals)
        normals.index_add_(0, i1, face_normals)
        normals.index_add_(0, i2, face_normals)
        self.vn = F.normalize(normals, dim=-1, eps=1e-8)
        return self


def canonical_mvc_parse_obj_face_token(token):
    parts = token.split('/')
    vi = int(parts[0]) - 1
    ti = int(parts[1]) - 1 if len(parts) > 1 and parts[1] else -1
    return vi, ti


def canonical_mvc_load_mtl_texture(obj_path):
    obj_path = Path(obj_path)
    mtl_name = None
    with open(obj_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('mtllib '):
                mtl_name = line.strip().split(maxsplit=1)[1]
                break
    if not mtl_name:
        return None
    mtl_path = obj_path.parent / mtl_name
    if not mtl_path.is_file():
        return None
    tex_name = None
    with open(mtl_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('map_Kd '):
                tex_name = line.strip().split(maxsplit=1)[1]
                break
    if not tex_name:
        return None
    tex_path = obj_path.parent / tex_name
    return tex_path if tex_path.is_file() else None


def canonical_mvc_load_textured_obj(obj_path, device, flip_texture_v=True):
    verts, uvs, faces, uv_faces = [], [], [], []
    with open(obj_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('v '):
                verts.append([float(v) for v in line.strip().split()[1:4]])
            elif line.startswith('vt '):
                uvs.append([float(v) for v in line.strip().split()[1:3]])
            elif line.startswith('f '):
                parsed = [canonical_mvc_parse_obj_face_token(tok) for tok in line.strip().split()[1:]]
                for i in range(1, len(parsed) - 1):
                    tri = [parsed[0], parsed[i], parsed[i + 1]]
                    faces.append([tri[0][0], tri[1][0], tri[2][0]])
                    uv_faces.append([tri[0][1], tri[1][1], tri[2][1]])

    if not verts or not faces:
        raise ValueError(f'Textured OBJ has no vertices/faces: {obj_path}')
    v = torch.tensor(np.asarray(verts, dtype=np.float32), device=device)
    f = torch.tensor(np.asarray(faces, dtype=np.int32), device=device)
    vt, ft = None, None
    if uvs and uv_faces and min(min(face) for face in uv_faces) >= 0:
        vt = torch.tensor(np.asarray(uvs, dtype=np.float32), device=device)
        ft = torch.tensor(np.asarray(uv_faces, dtype=np.int32), device=device)

    albedo = None
    tex_path = canonical_mvc_load_mtl_texture(obj_path)
    if tex_path is not None:
        image = Image.open(tex_path).convert('RGB')
        image_np = np.asarray(image, dtype=np.float32) / 255.0
        if flip_texture_v:
            image_np = image_np[::-1].copy()
        albedo = torch.tensor(image_np, device=device)

    return CanonicalMVCTexturedMesh(v=v, f=f, vt=vt, ft=ft, albedo=albedo)


__all__ = [
    "CanonicalMVCTexturedMesh",
    "canonical_mvc_load_mtl_texture",
    "canonical_mvc_load_textured_obj",
    "canonical_mvc_parse_obj_face_token",
]
