"""Target-hair overlap stage functions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from emma.paths import EMMS_DEPENDENCY_SOURCE_ROOT


def load_binding(checkpoint: Path) -> np.ndarray:
    model_args, _ = torch.load(str(checkpoint), map_location='cpu')
    return model_args[7].detach().long().cpu().numpy()


def parse_range(text: str) -> list[int]:
    out: list[int] = []
    for part in str(text).split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


@torch.no_grad()
def apply_single_motion_npz(gaussians, npz_path: str, fields: str) -> dict[str, float]:
    if not npz_path:
        return {}
    data = np.load(npz_path)
    selected = [field.strip() for field in str(fields).split(",") if field.strip()]
    valid = {"translation", "rotation", "neck_pose", "jaw_pose", "eyes_pose", "expr"}
    unknown = sorted(set(selected) - valid)
    if unknown:
        raise ValueError(f"Unknown motion fields: {unknown}; valid={sorted(valid)}")
    copied: dict[str, float] = {}
    for key in selected:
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
        copied[key] = float(torch.linalg.vector_norm(value).detach().cpu())
    if "dynamic_offset" in gaussians.flame_param:
        gaussians.flame_param["dynamic_offset"] = torch.zeros_like(gaussians.flame_param["dynamic_offset"])
        copied["dynamic_offset"] = 0.0
    if gaussians.flame_param_orig is not None:
        gaussians.flame_param_orig = {k: v.detach().clone() for k, v in gaussians.flame_param.items()}
    gaussians.select_mesh_by_timestep(0)
    return copied


def cam_id_from_name(cam, fallback: int) -> int:
    name = str(getattr(cam, 'image_name', '') or '')
    try:
        return int(name.rsplit('_', 1)[-1])
    except Exception:
        return int(fallback)


def make_contact_sheet(tiles: list[Image.Image], labels: list[str], out_path: Path, cols: int = 4) -> None:
    if not tiles:
        return
    w, h = tiles[0].size
    rows = int(np.ceil(len(tiles) / float(cols)))
    canvas = Image.new('RGB', (cols * w, rows * (h + 24)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, tile in enumerate(tiles):
        x = (i % cols) * w
        y = (i // cols) * (h + 24)
        draw.text((x + 5, y + 5), labels[i], fill=(0, 0, 0))
        canvas.paste(tile.convert('RGB'), (x, y + 24))
    canvas.save(out_path)


def detect_front_hair(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    fg = lum < 0.94
    top = yy < int(0.42 * h)
    center = (xx > int(0.15 * w)) & (xx < int(0.85 * w))
    return fg & top & center & ((lum < 0.30) | ((lum < 0.40) & (sat > 0.16)))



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



def largest_connected_component(mask: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return mask, {"component_count": 0, "largest_component_pixels": 0, "raw_pixels": 0}
    try:
        from scipy import ndimage

        labels, num = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
        if int(num) <= 1:
            return mask, {
                "component_count": int(num),
                "largest_component_pixels": int(mask.sum()),
                "raw_pixels": int(mask.sum()),
            }
        counts = np.bincount(labels.reshape(-1))
        counts[0] = 0
        keep = int(counts.argmax())
        out = labels == keep
        return out, {
            "component_count": int(num),
            "largest_component_pixels": int(out.sum()),
            "raw_pixels": int(mask.sum()),
        }
    except Exception:
        # Small dependency-free fallback for environments without scipy.
        h, w = mask.shape
        seen = np.zeros_like(mask, dtype=bool)
        best: list[tuple[int, int]] = []
        comp_count = 0
        for y in range(h):
            for x in range(w):
                if not mask[y, x] or seen[y, x]:
                    continue
                comp_count += 1
                stack = [(y, x)]
                seen[y, x] = True
                comp: list[tuple[int, int]] = []
                while stack:
                    cy, cx = stack.pop()
                    comp.append((cy, cx))
                    for ny in range(max(0, cy - 1), min(h, cy + 2)):
                        for nx in range(max(0, cx - 1), min(w, cx + 2)):
                            if mask[ny, nx] and not seen[ny, nx]:
                                seen[ny, nx] = True
                                stack.append((ny, nx))
                if len(comp) > len(best):
                    best = comp
        out = np.zeros_like(mask, dtype=bool)
        for y, x in best:
            out[y, x] = True
        return out, {
            "component_count": int(comp_count),
            "largest_component_pixels": int(out.sum()),
            "raw_pixels": int(mask.sum()),
        }


def resolve_parser_model(model: str) -> str:
    path = Path(model)
    if path.exists():
        return str(path)
    if model == "jonathandinu/face-parsing":
        snap_root = EMS4D_ROOT / "assets/hf_cache/hub/models--jonathandinu--face-parsing/snapshots"
        if snap_root.exists():
            snaps = sorted(p for p in snap_root.iterdir() if p.is_dir())
            if snaps:
                return str(snaps[-1])
    return model


@torch.no_grad()
def load_hair_parser(model_name: str, device: str, local_files_only: bool):
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    model_ref = resolve_parser_model(model_name)
    processor = AutoImageProcessor.from_pretrained(model_ref, local_files_only=local_files_only)
    model = SegformerForSemanticSegmentation.from_pretrained(model_ref, local_files_only=local_files_only)
    model.to(device).eval()
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    return processor, model, id2label, model_ref


@torch.no_grad()
def detect_hair_parser_loaded(
    rgb: np.ndarray,
    processor,
    model,
    id2label: dict[int, str],
    device: str,
    max_side: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    image_full = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB")
    image = fit_max_side(image_full, max_side)
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    logits = model(**inputs).logits
    logits = F.interpolate(logits, size=(image.height, image.width), mode="bilinear", align_corners=False)
    label_small = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)
    if image.size != image_full.size:
        label_img = Image.fromarray(label_small, "L").resize(image_full.size, Image.Resampling.NEAREST)
        label = np.asarray(label_img, dtype=np.uint8)
    else:
        label = label_small
    hair_ids = [idx for idx, name in id2label.items() if name == "hair"]
    raw_hair = np.zeros(label.shape, dtype=bool)
    for idx in hair_ids:
        raw_hair |= label == idx
    hair, component_stats = largest_connected_component(raw_hair)
    return hair, label, raw_hair, component_stats


@torch.no_grad()
def detect_front_hair_parser(
    rgb: np.ndarray,
    model_name: str,
    device: str,
    max_side: int,
    local_files_only: bool,
) -> tuple[np.ndarray, np.ndarray, dict[int, str], np.ndarray, dict[str, int]]:
    processor, model, id2label, _model_ref = load_hair_parser(model_name, device, local_files_only)
    hair, label, raw_hair, component_stats = detect_hair_parser_loaded(
        rgb, processor, model, id2label, device, max_side
    )
    return hair, label, id2label, raw_hair, component_stats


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


def iou_with_alpha(face_id: np.ndarray, alpha_path: Path | None) -> float:
    if alpha_path is None or not alpha_path.exists():
        return 0.0
    pred = face_id >= 0
    alpha = np.asarray(Image.open(alpha_path).convert('L').resize((face_id.shape[1], face_id.shape[0])), np.float32) > 32
    inter = float((pred & alpha).sum())
    union = float((pred | alpha).sum())
    return inter / max(union, 1.0)


def color_overlay(rgb: np.ndarray, mask: np.ndarray, color: tuple[float, float, float], alpha: float = 0.55) -> Image.Image:
    out = rgb.copy()
    out[mask] = out[mask] * (1 - alpha) + np.asarray(color, np.float32) * alpha
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))



def colorize_parser_label(label: np.ndarray, id2label: dict[int, str]) -> Image.Image:
    palette = {
        "background": (255, 255, 255),
        "skin": (244, 105, 66),
        "nose": (255, 170, 70),
        "eye_g": (120, 120, 120),
        "l_eye": (80, 170, 255),
        "r_eye": (80, 170, 255),
        "l_brow": (90, 65, 40),
        "r_brow": (90, 65, 40),
        "l_ear": (230, 100, 120),
        "r_ear": (230, 100, 120),
        "mouth": (200, 30, 120),
        "u_lip": (230, 60, 145),
        "l_lip": (230, 60, 145),
        "hair": (35, 65, 185),
        "hat": (100, 100, 180),
        "ear_r": (210, 120, 60),
        "neck_l": (180, 170, 85),
        "neck": (160, 210, 80),
        "cloth": (120, 120, 220),
    }
    out = np.zeros((*label.shape, 3), dtype=np.uint8) + 255
    for idx, name in id2label.items():
        out[label == idx] = palette.get(name, ((idx * 53) % 255, (idx * 97) % 255, (idx * 151) % 255))
    return Image.fromarray(out, "RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--front-image', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--vhap-param', required=True)
    ap.add_argument('--front-id', type=int, default=8)
    ap.add_argument('--front-camera-json', default='', help='Optional saved synthetic frontal camera JSON used instead of a GA scene front camera.')
    ap.add_argument('--motion-npz', default='', help='Optional FLAME npz copied after shape/static replacement for the front target view.')
    ap.add_argument('--motion-fields', default='translation,rotation,neck_pose,jaw_pose,eyes_pose,expr')
    ap.add_argument('--ga-timestep', type=int, default=0)
    ap.add_argument('--mesh-alpha', default='')
    ap.add_argument('--mesh-render-dir', default='')
    ap.add_argument('--camera-ids', default='')
    ap.add_argument('--face-hair-threshold', type=float, default=0.08)
    ap.add_argument('--hair-detect-mode', choices=['threshold', 'parser'], default='threshold')
    ap.add_argument('--parser-model', default='jonathandinu/face-parsing')
    ap.add_argument('--parser-device', default='cuda')
    ap.add_argument('--parser-max-side', type=int, default=1024)
    ap.add_argument('--parser-local-files-only', action='store_true')
    ap.add_argument('--source_path', default='data/cluster/ikarus/sqian/project/dynamic-head-avatars/code/multi-view-head-tracker/export/306_EMO-1_v16_DS2-0.5x_lmkSTAR_teethV3_SMOOTH_offsetS_whiteBg_maskBelowLine')
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    front = Path(args.front_image)
    mesh_render_dir = Path(args.mesh_render_dir) if args.mesh_render_dir else None
    requested_camera_ids = str(args.camera_ids or '').strip()
    camera_ids = parse_range(requested_camera_ids) if requested_camera_ids else [int(args.front_id)]
    if int(args.front_id) not in camera_ids:
        camera_ids = [int(args.front_id)] + camera_ids
    use_extra_front = bool(str(args.front_camera_json or '').strip())

    parser_bundle = None
    parser_id2label: dict[int, str] = {}
    parser_model_ref = ""
    if args.hair_detect_mode == 'parser':
        processor, parser_model, parser_id2label, parser_model_ref = load_hair_parser(
            args.parser_model,
            args.parser_device,
            bool(args.parser_local_files_only),
        )
        parser_bundle = (processor, parser_model, parser_id2label)

    loader_args = SimpleNamespace(
        checkpoint=args.checkpoint,
        out_dir=str(out / '_scene_tmp'),
        source_path=args.source_path,
        vhap_param=args.vhap_param,
        vhap_template_mesh='',
        flame_motion_source_dir='',
        flame_motion_fields='',
    )
    with torch.no_grad():
        gaussians, scene = load_gaussian_model(loader_args)
        copied_motion = apply_single_motion_npz(gaussians, args.motion_npz, args.motion_fields)
    mv_camera_ids = '' if (use_extra_front and not requested_camera_ids) else ','.join(str(x) for x in camera_ids)
    mv_args = SimpleNamespace(
        ga_mv_camera_ids=mv_camera_ids,
        ga_mv_timestep=int(args.ga_timestep),
        ga_mv_front_camera_ids='' if use_extra_front else str(args.front_id),
        ga_mv_front_gt_path=str(front),
        ga_mv_extra_front_camera_json=str(args.front_camera_json or ''),
        mv_camera_source='ga_scene',
    )
    mv_items, _ = build_ga_scene_multiview_items(scene, mv_args)
    cam_by_id = {}
    for fallback, item in zip(camera_ids, mv_items):
        cam = item[1]
        cam_by_id[cam_id_from_name(cam, fallback)] = cam
    for fallback, item in zip(camera_ids, mv_items):
        cam_by_id.setdefault(int(fallback), item[1])

    verts = gaussians.verts.detach().squeeze(0).cpu().numpy().astype(np.float32)
    faces = gaussians.faces.detach().squeeze(0).cpu().numpy().astype(np.int32)
    num_faces = int(faces.shape[0])
    face_score = np.zeros((num_faces,), np.float32)
    face_visible = np.zeros((num_faces,), dtype=bool)
    face_view_hits = np.zeros((num_faces,), np.float32)
    face_view_visible = np.zeros((num_faces,), np.float32)

    view_hair_tiles: list[Image.Image] = []
    view_reproject_tiles: list[Image.Image] = []
    view_score_tiles: list[Image.Image] = []
    view_labels: list[str] = []
    parser_component_stats_by_view: dict[str, dict[str, int]] = {}
    projection_ious: dict[str, dict[str, float]] = {}
    best_projection_by_view: dict[str, str] = {}
    first_rgb: np.ndarray | None = None
    first_hair_mask: np.ndarray | None = None
    first_parser_label: np.ndarray | None = None
    first_parser_raw_hair: np.ndarray | None = None

    mask_dir = out / 'view_masks'
    mask_dir.mkdir(parents=True, exist_ok=True)
    for cam_id in camera_ids:
        cam = cam_by_id[int(cam_id)]
        if int(cam_id) == int(args.front_id):
            img_path = front
        elif mesh_render_dir is not None:
            img_path = mesh_render_dir / f'00000_{int(cam_id):02d}.png'
        else:
            img_path = front
        if not img_path.exists():
            continue
        rgb = np.asarray(Image.open(img_path).convert('RGB'), np.float32) / 255.0
        if args.hair_detect_mode == 'parser':
            processor, parser_model, id2label = parser_bundle
            hair_mask, parser_label, parser_raw_hair, component_stats = detect_hair_parser_loaded(
                rgb,
                processor,
                parser_model,
                id2label,
                args.parser_device,
                int(args.parser_max_side),
            )
            parser_component_stats_by_view[str(cam_id)] = component_stats
            if first_parser_label is None:
                first_parser_label = parser_label
                first_parser_raw_hair = parser_raw_hair
        else:
            hair_mask = detect_front_hair(rgb)
            parser_label = None
            parser_raw_hair = None
            component_stats = {}
        if first_rgb is None:
            first_rgb = rgb
            first_hair_mask = hair_mask

        alpha_path = None
        if mesh_render_dir is not None:
            p = mesh_render_dir / '_mesh_alpha' / f'00000_{int(cam_id):02d}.png'
            if p.exists():
                alpha_path = p
        if alpha_path is None and int(cam_id) == int(args.front_id) and args.mesh_alpha:
            alpha_path = Path(args.mesh_alpha)

        variants = []
        for xf, yf, name in [
            (False, False, 'xN_yRenderFlip'),
            (False, True, 'xN_yNoFlip'),
            (True, False, 'xFlip_yRenderFlip'),
            (True, True, 'xFlip_yNoFlip'),
        ]:
            fid, _ = rasterize_face_ids(verts, faces, cam, xf, yf)
            variants.append((iou_with_alpha(fid, alpha_path), xf, yf, name, fid))
        variants.sort(key=lambda x: x[0], reverse=True)
        best_iou, _best_xf, _best_yf, best_name, face_id = variants[0]
        projection_ious[str(cam_id)] = {name: float(iou) for iou, _xf, _yf, name, _fid in variants}
        best_projection_by_view[str(cam_id)] = best_name

        valid = face_id >= 0
        total = np.bincount(face_id[valid].reshape(-1), minlength=num_faces).astype(np.float32)
        hit = np.bincount(face_id[valid & hair_mask].reshape(-1), minlength=num_faces).astype(np.float32)
        view_score = hit / np.maximum(total, 1.0)
        view_hair = view_score >= float(args.face_hair_threshold)
        face_score = np.maximum(face_score, view_score)
        face_visible |= total > 0
        face_view_hits += view_hair.astype(np.float32)
        face_view_visible += (total > 0).astype(np.float32)

        hair_faces_img = np.zeros(valid.shape, np.float32)
        hair_faces_img[valid] = view_hair[face_id[valid]].astype(np.float32)
        score_img = np.zeros(valid.shape, np.float32)
        score_img[valid] = np.clip(view_score[face_id[valid]], 0, 1)
        view_hair_tiles.append(color_overlay(rgb, hair_mask, (1, 0, 0)))
        view_reproject_tiles.append(color_overlay(rgb, hair_faces_img > 0.5, (0, 1, 0)))
        view_score_tiles.append(Image.fromarray((score_img * 255).astype(np.uint8), 'L').convert('RGB'))
        view_labels.append(f'cam {int(cam_id):02d}')
        Image.fromarray((hair_mask.astype(np.uint8) * 255), 'L').save(mask_dir / f'target_hair_detect_mask_{int(cam_id):02d}.png')
        Image.fromarray((hair_faces_img.astype(np.uint8) * 255), 'L').save(mask_dir / f'target_hair_reproject_faces_{int(cam_id):02d}.png')
        if parser_label is not None:
            Image.fromarray(parser_label, 'L').save(mask_dir / f'target_parser_label_ids_{int(cam_id):02d}.png')
            colorize_parser_label(parser_label, parser_id2label).save(mask_dir / f'target_parser_labels_color_{int(cam_id):02d}.png')

    face_hair = face_score >= float(args.face_hair_threshold)
    binding = load_binding(Path(args.checkpoint))
    gaussian_target_hair = np.zeros((binding.shape[0],), np.float32)
    gaussian_target_visible = np.zeros((binding.shape[0],), np.float32)
    face_idx = np.clip(binding, 0, num_faces - 1)
    gaussian_target_hair[:] = face_hair[face_idx].astype(np.float32)
    gaussian_target_visible[:] = face_visible[face_idx].astype(np.float32)
    gaussian_face_hair_score = face_score[face_idx].astype(np.float32)

    np.save(out / 'face_target_hair_score.npy', face_score.astype(np.float32))
    np.save(out / 'face_target_hair_binary.npy', face_hair.astype(np.float32))
    np.save(out / 'face_target_visible.npy', face_visible.astype(np.float32))
    np.save(out / 'face_target_hair_view_hits.npy', face_view_hits.astype(np.float32))
    np.save(out / 'face_target_visible_view_count.npy', face_view_visible.astype(np.float32))
    np.save(out / 'gaussian_target_hair_mesh_overlap.npy', gaussian_target_hair.astype(np.float32))
    np.save(out / 'gaussian_target_mesh_visible.npy', gaussian_target_visible.astype(np.float32))
    np.save(out / 'gaussian_target_hair_mesh_score.npy', gaussian_face_hair_score.astype(np.float32))
    # Compatibility copies for older diagnostics. New code should use target_* names.
    np.save(out / 'gaussian_front_hair_mesh_overlap.npy', gaussian_target_hair.astype(np.float32))
    np.save(out / 'gaussian_front_mesh_visible.npy', gaussian_target_visible.astype(np.float32))
    np.save(out / 'gaussian_front_hair_mesh_score.npy', gaussian_face_hair_score.astype(np.float32))
    np.save(out / 'face_front_hair_score.npy', face_score.astype(np.float32))
    np.save(out / 'face_front_hair_binary.npy', face_hair.astype(np.float32))
    np.save(out / 'face_front_visible.npy', face_visible.astype(np.float32))

    if first_hair_mask is None or first_rgb is None:
        raise RuntimeError('No target hair evidence images were processed.')
    Image.fromarray((first_hair_mask.astype(np.uint8) * 255), 'L').save(out / 'front_hair_detect_mask.png')
    if first_parser_label is not None:
        Image.fromarray(first_parser_label, 'L').save(out / 'front_parser_label_ids.png')
        colorize_parser_label(first_parser_label, parser_id2label).save(out / 'front_parser_labels_color.png')
        (out / 'front_parser_labels.json').write_text(json.dumps(parser_id2label, indent=2, ensure_ascii=False) + '\n')
    if first_parser_raw_hair is not None:
        Image.fromarray((first_parser_raw_hair.astype(np.uint8) * 255), 'L').save(out / 'front_parser_raw_hair_mask.png')

    # Visual panels.
    make_contact_sheet(view_hair_tiles, view_labels, out / 'target_hair_detect_multiview_panel.png')
    make_contact_sheet(view_reproject_tiles, view_labels, out / 'target_hair_reprojected_multiview_panel.png')
    make_contact_sheet(view_score_tiles, view_labels, out / 'target_hair_face_score_multiview_panel.png')

    rgb = first_rgb
    h, w = rgb.shape[:2]
    cam0 = int(camera_ids[0])
    first_reproj = view_reproject_tiles[0] if view_reproject_tiles else Image.fromarray((rgb * 255).astype(np.uint8))
    first_score = view_score_tiles[0] if view_score_tiles else Image.new('RGB', (w, h), (255, 255, 255))
    tiles = [
        (Image.fromarray((rgb * 255).astype(np.uint8)), f'view source cam {cam0:02d}'),
        (color_overlay(rgb, first_hair_mask, (1, 0, 0)), '2D detected target hair'),
        (first_reproj, 'target hair reprojected to mesh faces'),
        (first_score, 'face hair overlap score'),
    ]
    canvas = Image.new('RGB', (2 * w, 2 * (h + 26)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, (im, lab) in enumerate(tiles):
        x = (i % 2) * w
        y = (i // 2) * (h + 26)
        draw.text((x + 5, y + 5), lab, fill=(0, 0, 0))
        canvas.paste(im, (x, y + 26))
    canvas.save(out / 'front_hair_mesh_binding_overlap_panel.png')
    canvas.save(out / 'target_hair_mesh_binding_overlap_panel.png')

    meta = {
        'front_image': str(front),
        'mesh_render_dir': str(mesh_render_dir) if mesh_render_dir else '',
        'camera_ids': [int(x) for x in camera_ids],
        'vhap_param': args.vhap_param,
        'front_id': int(args.front_id),
        'front_camera_json': str(args.front_camera_json or ''),
        'ga_timestep': int(args.ga_timestep),
        'motion_npz': str(args.motion_npz or ''),
        'motion_fields': str(args.motion_fields or ''),
        'copied_motion_norms': copied_motion,
        'mesh_alpha': str(alpha_path) if alpha_path else '',
        'projection_variant_by_view': best_projection_by_view,
        'all_projection_ious_by_view': projection_ious,
        'hair_detect_mode': args.hair_detect_mode,
        'parser_model': parser_model_ref if args.hair_detect_mode == 'parser' else '',
        'parser_hair_component_filter': 'largest_connected_component_8conn_per_view' if args.hair_detect_mode == 'parser' else '',
        'parser_hair_component_stats_by_view': parser_component_stats_by_view,
        'face_hair_threshold': float(args.face_hair_threshold),
        'target_hair_face_count': int(face_hair.sum()),
        'target_visible_face_count': int(face_visible.sum()),
        'gaussian_target_hair_mesh_overlap_count': int((gaussian_target_hair > 0.5).sum()),
        'gaussian_target_mesh_visible_count': int((gaussian_target_visible > 0.5).sum()),
        'panel': str(out / 'target_hair_mesh_binding_overlap_panel.png'),
        'target_hair_detect_multiview_panel': str(out / 'target_hair_detect_multiview_panel.png'),
        'target_hair_reprojected_multiview_panel': str(out / 'target_hair_reprojected_multiview_panel.png'),
        'gaussian_map': str(out / 'gaussian_target_hair_mesh_overlap.npy'),
    }
    (out / 'summary.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(json.dumps(meta, indent=2))


class MapTargetHairBackendError(RuntimeError):
    """Raised when the target-hair backend cannot bind exactly."""


REFERENCE_SCRIPT = EMMS_DEPENDENCY_SOURCE_ROOT / (
    "emms-scientific-runtime-v1-adbd99b82822467dc326/ems4d/analysis/"
    "build_front_hair_overlap.py"
)
STAGE_FUNCTION_NAMES = (
    "load_binding",
    "parse_range",
    "apply_single_motion_npz",
    "cam_id_from_name",
    "make_contact_sheet",
    "detect_front_hair",
    "fit_max_side",
    "largest_connected_component",
    "resolve_parser_model",
    "load_hair_parser",
    "detect_hair_parser_loaded",
    "detect_front_hair_parser",
    "project_vertices",
    "rasterize_face_ids",
    "iou_with_alpha",
    "color_overlay",
    "colorize_parser_label",
    "main",
)


def run(argv: Sequence[str] | None = None) -> int:
    from emma.algorithms.editability.adapters.multiview import (
        install_canonical_multiview,
    )
    from emma.algorithms.editability.adapters.multiview_dependencies import (
        install_multiview_dependencies,
    )
    from emma.algorithms.editability.adapters.renderer import install_model_loader
    from emma.algorithms.editability.adapters.stage import (
        install_exact_stage,
        load_reference_stage,
        run_stage,
    )

    native_stage = sys.modules[__name__]
    detached, reference_path, stage_argv = load_reference_stage(
        argv, REFERENCE_SCRIPT, "_emms_detached_target_hair", MapTargetHairBackendError,
    )
    install_model_loader(detached)
    install_multiview_dependencies(detached)
    install_canonical_multiview(detached)
    dependency_names = (
        "argparse", "json", "SimpleNamespace", "Path", "np", "torch", "F", "Image",
        "ImageDraw", "EMS4D_ROOT", "load_gaussian_model", "build_ga_scene_multiview_items",
    )
    install_exact_stage(
        native=native_stage,
        detached=detached,
        function_names=STAGE_FUNCTION_NAMES,
        dependency_names=dependency_names,
        error_type=MapTargetHairBackendError,
    )
    return run_stage(detached.main, reference_path, stage_argv)

if __name__ == "__main__":
    raise SystemExit(run())
