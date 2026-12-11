"""Target-hair overlap stage functions."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from emma.algorithms.morphing.optimizer.rig.checkpoint import load_binding
import torch.nn.functional as F
from PIL import Image


from emma.algorithms.morphing.optimizer.views.scene_multiview import build_ga_scene_multiview_items
from emma.rendering.model import load_gaussian_model
from local_renderer import Renderer
from emma.algorithms.morphing.objectives.multiview.mesh import (
    canonical_mvc_load_textured_obj,
    canonical_mvc_render_textured_mesh,
)


@torch.no_grad()
def apply_neutral_motion(gaussians, path: Path) -> None:
    with np.load(path) as motion:
        data = dict(motion)
    for key in ("translation", "rotation", "neck_pose", "jaw_pose", "eyes_pose", "expr"):
        if key not in data or key not in gaussians.flame_param:
            continue
        target = gaussians.flame_param[key]
        value = torch.from_numpy(data[key]).to(device=target.device, dtype=target.dtype)
        if value.dim() == target.dim() and value.shape[0] == 1:
            value = value[0]
        if value.shape != target.shape[1:]:
            raise RuntimeError(
                f"{key} shape mismatch: npz {tuple(value.shape)} vs target timestep {tuple(target.shape[1:])}"
            )
        gaussians.flame_param[key] = value.unsqueeze(0).expand(target.shape[0], *value.shape).clone()
    if "dynamic_offset" in gaussians.flame_param:
        gaussians.flame_param["dynamic_offset"] = torch.zeros_like(gaussians.flame_param["dynamic_offset"])
    if gaussians.flame_param_orig is not None:
        gaussians.flame_param_orig = {k: v.detach().clone() for k, v in gaussians.flame_param.items()}
    gaussians.select_mesh_by_timestep(0)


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


def project_vertices(verts: np.ndarray, cam, x_flip: bool, y_flip: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    device = cam.full_proj_transform.device
    v = torch.from_numpy(verts.astype(np.float32)).to(device=device)
    ones = torch.ones((v.shape[0], 1), dtype=v.dtype, device=device)
    pts = torch.cat([v, ones], dim=1)
    mvp = cam.full_proj_transform.to(device=device, dtype=v.dtype)
    clip = pts @ mvp
    ww = clip[:, 3].clamp_min(1e-8)
    ndc = clip[:, :3] / ww[:, None]
    if x_flip:
        x = (1.0 - (ndc[:, 0] * 0.5 + 0.5)) * float(cam.image_width - 1)
    else:
        x = (ndc[:, 0] * 0.5 + 0.5) * float(cam.image_width - 1)
    if y_flip:
        y = (ndc[:, 1] * 0.5 + 0.5) * float(cam.image_height - 1)
    else:
        y = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * float(cam.image_height - 1)
    return x.detach().cpu().numpy(), y.detach().cpu().numpy(), ndc[:, 2].detach().cpu().numpy()


def rasterize_face_ids(verts: np.ndarray, faces: np.ndarray, cam, x_flip: bool, y_flip: bool) -> tuple[np.ndarray, np.ndarray]:
    h, w = int(cam.image_height), int(cam.image_width)
    px, py, pz = project_vertices(verts, cam, x_flip, y_flip)
    face_id = np.full((h, w), -1, dtype=np.int32)
    zbuf = np.full((h, w), np.inf, dtype=np.float32)
    eps = 1e-4
    for fidx, tri in enumerate(faces.astype(np.int64)):
        xs = px[tri]
        ys = py[tri]
        zs = pz[tri]
        if not np.all(np.isfinite(xs)) or not np.all(np.isfinite(ys)) or not np.all(np.isfinite(zs)):
            continue
        x0, x1 = max(0, int(np.floor(xs.min()))), min(w - 1, int(np.ceil(xs.max())))
        y0, y1 = max(0, int(np.floor(ys.min()))), min(h - 1, int(np.ceil(ys.max())))
        if x1 < x0 or y1 < y0:
            continue
        xa, xb, xc = xs
        ya, yb, yc = ys
        za, zb, zc = zs
        denom = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        if abs(float(denom)) < 1e-12:
            continue
        gx, gy = np.meshgrid(
            np.arange(x0, x1 + 1, dtype=np.float32) + 0.5,
            np.arange(y0, y1 + 1, dtype=np.float32) + 0.5,
        )
        wa = ((yb - yc) * (gx - xc) + (xc - xb) * (gy - yc)) / denom
        wb = ((yc - ya) * (gx - xc) + (xa - xc) * (gy - yc)) / denom
        wc = 1.0 - wa - wb
        inside = (wa >= -eps) & (wb >= -eps) & (wc >= -eps)
        if not inside.any():
            continue
        zz = wa * za + wb * zb + wc * zc
        sub_z = zbuf[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (zz < sub_z)
        if upd.any():
            sub_id = face_id[y0:y1 + 1, x0:x1 + 1]
            sub_z[upd] = zz[upd]
            sub_id[upd] = int(fidx)
    return face_id, zbuf


@torch.no_grad()
def build_target_hair(
    checkpoint: Path, source_scene: Path, target_param: Path, target_obj: Path,
    front: Path, camera: Path, neutral_motion: Path, parser_snapshot: Path, out: Path,
) -> None:
    """Locate target hair on the fitted FLAME surface in the calibrated front view."""
    out.mkdir(parents=True, exist_ok=False)
    processor, parser = load_hair_parser(parser_snapshot)
    with Image.open(front) as image:
        rgb = np.asarray(image.convert("RGB"), np.float32) / 255.0
    hair = parse_hair(rgb, processor, parser)

    gaussians, scene = load_gaussian_model(SimpleNamespace(
        checkpoint=str(checkpoint), out_dir=str(out / "_scene_tmp"),
        source_path=str(source_scene), vhap_param=str(target_param),
    ))
    apply_neutral_motion(gaussians, neutral_motion)
    items, _ = build_ga_scene_multiview_items(scene, SimpleNamespace(
        ga_mv_camera_ids="", ga_mv_timestep=0,
        ga_mv_front_gt_path=str(front), ga_mv_extra_front_camera_json=str(camera),
    ))
    if len(items) != 1:
        raise RuntimeError(f"Expected one calibrated front view, got {len(items)}")
    front_camera = items[0][1]

    # Match the opacity threshold used for the former 8-bit frontal PNG.
    mesh = canonical_mvc_load_textured_obj(str(target_obj), device=gaussians._xyz.device)
    mesh.auto_normal()
    rendered = canonical_mvc_render_textured_mesh(
        Renderer(), mesh, gaussians, front_camera, bg_white=True,
        spp=1, use_obj_vertices=False, camera_mode="current",
    )
    alpha = rendered["alpha"].detach().float().cpu().clamp(0, 1)
    silhouette = alpha.mul(255).add_(0.5).to(torch.uint8).squeeze().numpy() > 32

    vertices = gaussians.verts.detach().squeeze(0).cpu().numpy().astype(np.float32)
    faces = gaussians.faces.detach().squeeze(0).cpu().numpy().astype(np.int32)
    variants = []
    for flip_x, flip_y in ((False, False), (False, True), (True, False), (True, True)):
        ids, _ = rasterize_face_ids(vertices, faces, front_camera, flip_x, flip_y)
        visible = ids >= 0
        iou = (visible & silhouette).sum() / max((visible | silhouette).sum(), 1)
        variants.append((iou, ids))
    _, ids = max(variants, key=lambda entry: entry[0])
    visible = ids >= 0
    hits = np.bincount(ids[visible & hair], minlength=len(faces)).astype(np.float32)
    pixels = np.bincount(ids[visible], minlength=len(faces)).astype(np.float32)
    binding = load_binding(checkpoint).clip(0, len(faces) - 1)

    np.save(out / "gaussian_target_hair_mesh_overlap.npy", (hits / np.maximum(pixels, 1.0) >= 0.08)[binding].astype(np.float32))
    np.save(out / "gaussian_target_mesh_visible.npy", (pixels > 0)[binding].astype(np.float32))
