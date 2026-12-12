"""Measure source hair across training cameras and target hair in the fitted portrait."""

from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from local_renderer import Renderer
from mesh_renderer import NVDiffRenderer
from optimization_full_gs_confidence_canonical_mvc import (
    canonical_mvc_load_textured_obj, canonical_mvc_render_textured_mesh,
)

from emma.algorithms.editability.materials import HAIR_LIKE, SourceMaterials
from emma.algorithms.editability.projection import matching_face_ids, projected_hair
from emma.algorithms.morphing.optimizer.views.cameras import (
    build_minicam_from_saved_json, pick_reference_scene_camera,
)
from emma.rendering.model import render
from emma.rendering.multiview import scene_cameras


class SourceHair(NamedTuple):
    core: np.ndarray
    boundary: np.ndarray
    weak: np.ndarray


class TargetHair(NamedTuple):
    hair: np.ndarray
    visible: np.ndarray


def fit_max_side(img: Image.Image, max_side: int) -> Image.Image:
    if max_side <= 0:
        return img
    scale = min(1.0, float(max_side) / float(max(img.size)))
    if scale >= 1.0:
        return img
    return img.resize(
        (max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale)))),
        Image.Resampling.BICUBIC,
    )


def largest_connected_component(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    if count <= 1:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def load_hair_parser(snapshot: Path):
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    processor = AutoImageProcessor.from_pretrained(snapshot, local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(snapshot, local_files_only=True)
    model.to("cuda").eval()
    return processor, model


@torch.no_grad()
def parse_hair(rgb: np.ndarray, processor, model) -> np.ndarray:
    original = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB")
    image = fit_max_side(original, 1024)
    inputs = processor(images=image, return_tensors="pt")
    logits = model(**{key: value.to("cuda") for key, value in inputs.items()}).logits
    logits = F.interpolate(logits, size=(image.height, image.width), mode="bilinear", align_corners=False)
    label = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)
    if image.size != original.size:
        label = np.asarray(Image.fromarray(label, "L").resize(original.size, Image.Resampling.NEAREST))
    hair_ids = [int(idx) for idx, name in model.config.id2label.items() if name == "hair"]
    return largest_connected_component(np.isin(label, hair_ids))


@torch.no_grad()
def source_hair(gaussians, scene, source: SourceMaterials, parser, camera_ids) -> SourceHair:
    """Measure hair evidence on frame zero, before neutralizing the source pose."""
    binding = source.binding
    n = binding.size
    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    mesh_renderer = NVDiffRenderer()
    bg = torch.tensor([1.0, 1.0, 1.0], device='cuda')
    verts = gaussians.verts.detach().squeeze(0).cpu().numpy().astype(np.float32)
    faces = gaussians.faces.detach().squeeze(0).cpu().numpy().astype(np.int32)
    num_faces = int(faces.shape[0])

    seen = torch.zeros(n, dtype=torch.bool, device="cuda")
    projected = torch.zeros_like(seen)
    face_total = np.zeros((num_faces,), np.float64)
    face_hit = np.zeros((num_faces,), np.float64)

    for _, _, cam in scene_cameras(scene, 0, camera_ids):
        pkg = render(cam, gaussians, pipe, bg)
        rgb_t = pkg['render'].detach().float().cpu().clamp(0, 1)
        rgb = rgb_t.permute(1, 2, 0).numpy()
        hair_mask = parse_hair(rgb, *parser)

        mesh = mesh_renderer.render_from_camera(gaussians.verts, gaussians.faces, cam)
        alpha = mesh["rgba"][0, :, :, 3].to(pkg["render"]).clamp(0, 1)
        if alpha.shape != hair_mask.shape:
            alpha = F.interpolate(alpha[None, None], size=hair_mask.shape, mode="bilinear", align_corners=False)[0, 0]
        face_id = matching_face_ids(verts, faces, cam, alpha.float().cpu().numpy() > 0.2)
        valid_face = face_id >= 0
        face_total += np.bincount(face_id[valid_face].reshape(-1), minlength=num_faces).astype(np.float64)
        face_hit += np.bincount(face_id[valid_face & hair_mask].reshape(-1), minlength=num_faces).astype(np.float64)

        ids = pkg.get('gs_render_id', None)
        final_t = torch.from_numpy(hair_mask).to(device='cuda')
        if ids is not None:
            ids = ids.detach()
            while ids.dim() > 2:
                ids = ids[0]
            if tuple(ids.shape) != tuple(hair_mask.shape):
                ids = F.interpolate(ids.float()[None, None], size=hair_mask.shape, mode='nearest')[0, 0].long()
            ids = torch.nan_to_num(ids.float(), nan=-1).long().to('cuda')
            valid_pix = (ids >= 0) & (ids < n)
            seen[torch.unique(ids[final_t & valid_pix])] = True
        projected |= projected_hair(gaussians, cam, final_t)

    hair_faces = (face_hit / np.maximum(face_total, 1.0)) >= 0.08
    on_hair = hair_faces[binding.clip(0, num_faces - 1)]
    lum, sat = source.luminance, source.saturation
    dark_scalp = (source.fine == 18) & (lum < 0.38) & ((sat > 0.12) | (lum < 0.30))
    # A single visible splat is strong evidence. Restrict every category to hair-like material.
    candidate = source.material == HAIR_LIKE
    core = candidate & (seen.cpu().numpy() | (on_hair & dark_scalp))
    boundary = candidate & ~core & (on_hair | dark_scalp | projected.cpu().numpy())
    return SourceHair(core, boundary, candidate & ~(core | boundary))


@torch.no_grad()
def target_hair(gaussians, scene, front, camera, target_obj, parser) -> TargetHair:
    """Project the fitted neutral mesh into the same camera as the stylized portrait."""
    with Image.open(front) as image:
        rgb = np.asarray(image.convert("RGB"), np.float32) / 255.0
    hair = parse_hair(rgb, *parser)
    front_camera, _, _ = build_minicam_from_saved_json(camera, pick_reference_scene_camera(scene))

    # Match the opacity threshold used for the former 8-bit frontal PNG.
    mesh = canonical_mvc_load_textured_obj(str(target_obj), device=gaussians._xyz.device)
    rendered = canonical_mvc_render_textured_mesh(
        Renderer(), mesh, gaussians, front_camera, bg_white=True,
        spp=1, use_obj_vertices=False, camera_mode="current",
    )
    alpha = rendered["alpha"].detach().float().cpu().clamp(0, 1)
    silhouette = alpha.mul(255).add_(0.5).to(torch.uint8).squeeze().numpy() > 32

    vertices = gaussians.verts.detach().squeeze(0).cpu().numpy().astype(np.float32)
    faces = gaussians.faces.detach().squeeze(0).cpu().numpy().astype(np.int32)
    ids = matching_face_ids(vertices, faces, front_camera, silhouette)
    visible = ids >= 0
    hits = np.bincount(ids[visible & hair], minlength=len(faces)).astype(np.float32)
    pixels = np.bincount(ids[visible], minlength=len(faces)).astype(np.float32)
    binding = gaussians.binding.long().cpu().numpy().clip(0, len(faces) - 1)

    hair_faces = hits / np.maximum(pixels, 1.0) >= 0.08
    return TargetHair(hair_faces[binding], pixels[binding] > 0)
