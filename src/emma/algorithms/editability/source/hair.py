"""Source-hair multiview stage functions."""

from __future__ import annotations

import argparse
import json
import sys
from argparse import ArgumentParser
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from emma.paths import EMMS_DEPENDENCY_SOURCE_ROOT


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


def build_args(out_dir: Path, checkpoint: str, source_path: str):
    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    argv = [
        '--source_path', source_path,
        '--model_path', str(out_dir / 'scene_tmp'),
        '--white_background',
        '--eval',
        '--bind_to_mesh',
    ]
    args = parser.parse_args(argv)
    args.checkpoint = checkpoint
    args.different_data = True
    args.white_background = True
    Path(args.model_path).mkdir(parents=True, exist_ok=True)
    return args, lp.extract(args), op.extract(args), pp.extract(args)


def parse_cam_id(cam) -> int | None:
    name = str(getattr(cam, 'image_name', '') or '')
    try:
        return int(name.rsplit('_', 1)[-1])
    except Exception:
        return None


def parse_timestep(cam) -> int | None:
    timestep = getattr(cam, 'timestep', None)
    if timestep is not None:
        return int(timestep)
    name = str(getattr(cam, 'image_name', '') or '')
    try:
        return int(name.split('_', 1)[0])
    except Exception:
        return None


def pick_cam(scene, cam_id: int, timestep: int):
    for table_name in ('train_cameras', 'val_cameras', 'test_cameras'):
        table = getattr(scene, table_name, {}) or {}
        for cam in table.get(1.0, []):
            if parse_cam_id(cam) == cam_id and parse_timestep(cam) == timestep:
                return cam
    raise RuntimeError(f'No camera id={cam_id}, timestep={timestep}')


def load_binding(checkpoint: Path) -> np.ndarray:
    params, _ = torch.load(str(checkpoint), map_location='cpu')
    return params[7].detach().long().cpu().numpy().astype(np.int64)


def load_parser(model_name: str, device: str, local_files_only: bool):
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    model_ref = resolve_parser_model(model_name)
    processor = AutoImageProcessor.from_pretrained(model_ref, local_files_only=local_files_only)
    model = SegformerForSemanticSegmentation.from_pretrained(model_ref, local_files_only=local_files_only)
    model.to(device).eval()
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    hair_ids = [idx for idx, name in id2label.items() if name == 'hair']
    return processor, model, hair_ids, id2label


@torch.no_grad()
def parse_hair(rgb: np.ndarray, processor, model, hair_ids: list[int], device: str, max_side: int) -> tuple[np.ndarray, np.ndarray]:
    image_full = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), 'RGB')
    image = fit_max_side(image_full, int(max_side))
    inputs = processor(images=image, return_tensors='pt')
    inputs = {k: v.to(device) for k, v in inputs.items()}
    logits = model(**inputs).logits
    logits = F.interpolate(logits, size=(image.height, image.width), mode='bilinear', align_corners=False)
    label_small = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)
    if image.size != image_full.size:
        label = np.asarray(Image.fromarray(label_small, 'L').resize(image_full.size, Image.Resampling.NEAREST), dtype=np.uint8)
    else:
        label = label_small
    raw = np.zeros(label.shape, dtype=bool)
    for idx in hair_ids:
        raw |= label == idx
    hair, _stats = largest_connected_component(raw)
    return hair, label


def alpha_iou(face_id: np.ndarray, alpha: np.ndarray) -> float:
    pred = face_id >= 0
    gt = np.asarray(alpha).squeeze() > 0.2
    if gt.shape != pred.shape:
        gt = np.asarray(Image.fromarray((gt.astype(np.uint8) * 255), 'L').resize((pred.shape[1], pred.shape[0]), Image.Resampling.NEAREST)) > 0
    inter = float((pred & gt).sum())
    union = float((pred | gt).sum())
    return inter / max(union, 1.0)


def overlay(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.52) -> Image.Image:
    out = (np.clip(rgb, 0, 1) * 255).astype(np.float32)
    m = np.asarray(mask, dtype=bool)
    out[m] = out[m] * (1.0 - alpha) + np.asarray(color, np.float32) * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), 'RGB')


def add_label(img: Image.Image, text: str) -> Image.Image:
    img = img.copy()
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, min(img.width, 270), 24), fill=(255, 255, 255))
    draw.text((5, 5), text, fill=(0, 0, 0))
    return img


def save_contact(images: list[Image.Image], path: Path, cols: int = 4, max_w: int = 360) -> None:
    if not images:
        return
    resized = []
    for img in images:
        scale = min(1.0, float(max_w) / float(img.width))
        if scale < 1.0:
            img = img.resize((int(round(img.width * scale)), int(round(img.height * scale))), Image.Resampling.BILINEAR)
        resized.append(img)
    w = max(i.width for i in resized)
    h = max(i.height for i in resized)
    rows = int(np.ceil(len(resized) / cols))
    canvas = Image.new('RGB', (cols * w, rows * h), 'white')
    for idx, img in enumerate(resized):
        canvas.paste(img, ((idx % cols) * w, (idx // cols) * h))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description='Build source-human hair maps from multiview rendered 3DGS evidence.')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--source-path', required=True)
    ap.add_argument('--material-dir', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--camera-ids', default='0-15')
    ap.add_argument('--ga-timestep', type=int, default=0)
    ap.add_argument('--parser-model', default='jonathandinu/face-parsing')
    ap.add_argument('--parser-device', default='cuda')
    ap.add_argument('--parser-max-side', type=int, default=1024)
    ap.add_argument('--parser-local-files-only', action='store_true')
    ap.add_argument('--face-hair-threshold', type=float, default=0.08)
    ap.add_argument('--min-view-count', type=float, default=1.0)
    ap.add_argument('--projected-mask-dilate', type=int, default=5)
    ap.add_argument(
        '--selection-mode',
        choices=['id', 'projected', 'id_or_projected'],
        default='id_or_projected',
        help=(
            'How to turn parser hair pixels into source hair Gaussians. '
            'id uses only renderer gs_render_id hits and is the cleanest; '
            'projected uses Gaussian center projection; id_or_projected is the older broad mode.'
        ),
    )
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ga_args, dataset, opt, pipe = build_args(out, args.checkpoint, args.source_path)
    gaussians = FlameGaussianModel(dataset.sh_degree, dataset.disable_flame_static_offset, dataset.not_finetune_flame_params)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    load_checkpoint(gaussians, opt, str(args.checkpoint), different_data=True)
    gaussians.select_mesh_by_timestep(int(args.ga_timestep))
    n = int(gaussians.get_xyz.shape[0])

    processor, parser_model, hair_ids, id2label = load_parser(args.parser_model, args.parser_device, bool(args.parser_local_files_only))
    mesh_renderer = NVDiffRenderer()
    bg = torch.tensor([1.0, 1.0, 1.0], device='cuda')
    camera_ids = parse_range(args.camera_ids)
    binding = load_binding(Path(args.checkpoint))
    verts = gaussians.verts.detach().squeeze(0).cpu().numpy().astype(np.float32)
    faces = gaussians.faces.detach().squeeze(0).cpu().numpy().astype(np.int32)
    num_faces = int(faces.shape[0])

    render_view_count = torch.zeros(n, device='cuda')
    id_view_count = torch.zeros(n, device='cuda')
    projected_view_count = torch.zeros(n, device='cuda')
    visible_pixel_count = torch.zeros(n, device='cuda')
    parser_hair_pixel_count = torch.zeros(n, device='cuda')
    face_total = np.zeros((num_faces,), np.float64)
    face_hit = np.zeros((num_faces,), np.float64)
    records = []
    stats = []

    for cam_id in camera_ids:
        cam = pick_cam(scene, cam_id, int(args.ga_timestep))
        pkg = render(cam, gaussians, pipe, bg)
        rgb_t = pkg['render'].detach().float().cpu().clamp(0, 1)
        rgb = rgb_t.permute(1, 2, 0).numpy()
        hair_mask, parser_label = parse_hair(rgb, processor, parser_model, hair_ids, args.parser_device, int(args.parser_max_side))

        mesh_alpha = render_current_bound_mesh_alpha(mesh_renderer, gaussians, cam, ref=pkg['render']).detach().float().cpu().numpy().squeeze()
        variants = []
        for xf, yf, name in [(False, False, 'xN_yRenderFlip'), (False, True, 'xN_yNoFlip'), (True, False, 'xFlip_yRenderFlip'), (True, True, 'xFlip_yNoFlip')]:
            fid, _ = rasterize_face_ids(verts, faces, cam, xf, yf)
            variants.append((alpha_iou(fid, mesh_alpha), name, fid))
        variants.sort(key=lambda x: x[0], reverse=True)
        best_iou, best_name, face_id = variants[0]
        valid_face = face_id >= 0
        face_total += np.bincount(face_id[valid_face].reshape(-1), minlength=num_faces).astype(np.float64)
        face_hit += np.bincount(face_id[valid_face & hair_mask].reshape(-1), minlength=num_faces).astype(np.float64)

        id_selected = torch.zeros(n, device='cuda', dtype=torch.bool)
        projected_selected = torch.zeros(n, device='cuda', dtype=torch.bool)
        idmask_np = np.zeros(hair_mask.shape, dtype=bool)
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
            if bool(valid_pix.any()):
                visible_pixel_count += torch.bincount(ids[valid_pix].reshape(-1), minlength=n).float()[:n]
            pix = final_t & valid_pix
            if bool(pix.any()):
                parser_hair_pixel_count += torch.bincount(ids[pix].reshape(-1), minlength=n).float()[:n]
                id_selected[torch.unique(ids[pix].reshape(-1))] = True
        proj_mask = final_t.float()[None]
        k = int(args.projected_mask_dilate)
        if k > 0:
            if k % 2 == 0:
                k += 1
            proj_mask = F.max_pool2d(proj_mask[None], kernel_size=k, stride=1, padding=k // 2)[0]
        proj_bool = proj_mask[0] > 0.5
        u, v, valid, width, height = project_gaussian_centers_to_pixels(gaussians, cam)
        ui = u.round().long().clamp(0, int(width) - 1)
        vi = v.round().long().clamp(0, int(height) - 1)
        sel = valid & proj_bool[vi, ui]
        if bool(sel.any()):
            projected_selected |= sel.to(device=projected_selected.device)
        if args.selection_mode == 'id':
            selected = id_selected
        elif args.selection_mode == 'projected':
            selected = projected_selected
        else:
            selected = id_selected | projected_selected
        if bool(id_selected.any()):
            idmask = final_t & (ids >= 0) & (ids < n) if ids is not None else torch.zeros_like(final_t, dtype=torch.bool)
            idmask_np |= idmask.detach().cpu().numpy()
        if args.selection_mode != 'id' and bool(projected_selected.any()):
            idmask_np[vi[projected_selected].detach().cpu().numpy(), ui[projected_selected].detach().cpu().numpy()] = True
        render_view_count += selected.float()
        id_view_count += id_selected.float()
        projected_view_count += projected_selected.float()

        records.append({
            'cam_id': cam_id,
            'rgb': rgb,
            'hair_mask': hair_mask,
            'face_id': face_id,
            'selected_px': idmask_np,
            'projection': best_name,
            'projection_iou': float(best_iou),
        })
        stats.append({
            'cam': cam_id,
            'hair_pixels': int(hair_mask.sum()),
            'selected_gaussians': int(selected.sum().item()),
            'id_selected_gaussians': int(id_selected.sum().item()),
            'projected_selected_gaussians': int(projected_selected.sum().item()),
            'projection': best_name,
            'projection_iou': float(best_iou),
        })

    render_mask = (render_view_count.detach().cpu().numpy() >= float(args.min_view_count))
    id_mask = (id_view_count.detach().cpu().numpy() >= float(args.min_view_count))
    projected_mask = (projected_view_count.detach().cpu().numpy() >= float(args.min_view_count))
    face_score = face_hit / np.maximum(face_total, 1.0)
    face_hair = face_score >= float(args.face_hair_threshold)
    face_idx = np.clip(binding, 0, num_faces - 1)
    mesh_mask = np.zeros((binding.shape[0],), dtype=bool)
    mesh_mask[:] = face_hair[face_idx]
    label_rgb_mask = source_label_rgb_hair(Path(args.material_dir), n)
    candidate_mask = source_hair_candidate(Path(args.material_dir), n)
    mesh_mask = mesh_mask[:n]
    final_mask = render_mask | (mesh_mask & label_rgb_mask)
    visible_np = visible_pixel_count.detach().cpu().numpy().astype(np.float32)
    hair_np = parser_hair_pixel_count.detach().cpu().numpy().astype(np.float32)
    id_precision_np = hair_np / np.maximum(visible_np, 1.0)

    # Renderer gs_render_id is clean, but too sparse to be the only source-hair
    # confidence.  Routing uses a stabilized confidence: core when parser-visible
    # mesh hair faces agree with dark source-hair appearance; boundary when one
    # cue is present; spill for the remaining broad candidate pool.
    source_boundary_mask = candidate_mask & ~final_mask & (mesh_mask | label_rgb_mask | id_mask | projected_mask)
    precision_np = np.zeros((n,), dtype=np.float32)
    precision_np[candidate_mask] = 0.10
    precision_np[source_boundary_mask] = 0.50
    precision_np[final_mask] = 1.00
    precision_np = np.maximum(precision_np, id_precision_np.astype(np.float32))

    np.save(out / 'gaussian_source_hair_render_mv.npy', render_mask.astype(np.float32))
    np.save(out / 'gaussian_source_hair_id_mv.npy', id_mask.astype(np.float32))
    np.save(out / 'gaussian_source_hair_projected_mv.npy', projected_mask.astype(np.float32))
    np.save(out / 'gaussian_source_hair_mesh_mv.npy', mesh_mask.astype(np.float32))
    np.save(out / 'gaussian_source_hair_label_rgb.npy', label_rgb_mask.astype(np.float32))
    np.save(out / 'gaussian_source_hair_candidate.npy', candidate_mask.astype(np.float32))
    np.save(out / 'gaussian_source_hair_final_mv.npy', final_mask.astype(np.float32))
    np.save(out / 'gaussian_source_hair_id_precision.npy', id_precision_np.astype(np.float32))
    np.save(out / 'gaussian_source_hair_visible_pixel_count.npy', visible_np)
    np.save(out / 'gaussian_source_hair_parser_pixel_count.npy', hair_np)
    np.save(out / 'gaussian_source_hair_precision.npy', precision_np.astype(np.float32))
    np.save(out / 'gaussian_source_hair_render_view_count.npy', render_view_count.detach().cpu().numpy().astype(np.float32))
    np.save(out / 'gaussian_source_hair_id_view_count.npy', id_view_count.detach().cpu().numpy().astype(np.float32))
    np.save(out / 'gaussian_source_hair_projected_view_count.npy', projected_view_count.detach().cpu().numpy().astype(np.float32))
    np.save(out / 'face_source_hair_score.npy', face_score.astype(np.float32))
    np.save(out / 'face_source_hair_binary.npy', face_hair.astype(np.float32))

    imgs_render, imgs_parser, imgs_mesh, imgs_selected = [], [], [], []
    for rec in records:
        rgb = rec['rgb']
        face_id = rec['face_id']
        mesh_hair_img = np.zeros(rec['hair_mask'].shape, dtype=bool)
        valid_face = face_id >= 0
        mesh_hair_img[valid_face] = face_hair[face_id[valid_face]]
        imgs_render.append(add_label(Image.fromarray((rgb * 255).astype(np.uint8), 'RGB'), f"cam {rec['cam_id']:02d} source render"))
        imgs_parser.append(add_label(overlay(rgb, rec['hair_mask'], (255, 20, 20)), f"cam {rec['cam_id']:02d} parser hair"))
        imgs_mesh.append(add_label(overlay(rgb, mesh_hair_img, (20, 220, 40)), f"cam {rec['cam_id']:02d} mesh hair face"))
        imgs_selected.append(add_label(overlay(rgb, rec['selected_px'], (255, 0, 220), 0.75), f"cam {rec['cam_id']:02d} selected splats"))
    save_contact(imgs_render, out / 'source_render_4x4.png')
    save_contact(imgs_parser, out / 'parser_hair_overlay_4x4.png')
    save_contact(imgs_mesh, out / 'mesh_hair_face_overlay_4x4.png')
    save_contact(imgs_selected, out / 'selected_gaussian_overlay_4x4.png')

    summary = {
        'checkpoint': args.checkpoint,
        'source_path': args.source_path,
        'material_dir': args.material_dir,
        'n': n,
        'camera_ids': camera_ids,
        'parser_model': resolve_parser_model(args.parser_model),
        'hair_ids': hair_ids,
        'face_hair_threshold': float(args.face_hair_threshold),
        'min_view_count': float(args.min_view_count),
        'projected_mask_dilate': int(args.projected_mask_dilate),
        'selection_mode': args.selection_mode,
        'counts': {
            'source_hair_label_rgb': int(label_rgb_mask.sum()),
            'source_hair_render_mv': int(render_mask.sum()),
            'source_hair_id_mv': int(id_mask.sum()),
            'source_hair_projected_mv': int(projected_mask.sum()),
            'source_hair_mesh_mv': int(mesh_mask.sum()),
            'source_hair_candidate': int(candidate_mask.sum()),
            'source_hair_final_mv': int(final_mask.sum()),
            'source_hair_boundary_mv': int(source_boundary_mask.sum()),
            'id_precision_core_070': int((candidate_mask & (id_precision_np >= 0.70)).sum()),
            'precision_core_070': int((candidate_mask & (precision_np >= 0.70)).sum()),
            'precision_boundary_030_070': int((candidate_mask & (precision_np >= 0.30) & (precision_np < 0.70)).sum()),
            'precision_spill_lt030': int((candidate_mask & (precision_np < 0.30)).sum()),
            'render_not_label_rgb': int((render_mask & ~label_rgb_mask).sum()),
            'label_rgb_not_render': int((label_rgb_mask & ~render_mask).sum()),
            'final_not_label_rgb': int((final_mask & ~label_rgb_mask).sum()),
        },
        'per_view': stats,
        'outputs': {
            'source_render_4x4': str(out / 'source_render_4x4.png'),
            'parser_hair_overlay_4x4': str(out / 'parser_hair_overlay_4x4.png'),
            'mesh_hair_face_overlay_4x4': str(out / 'mesh_hair_face_overlay_4x4.png'),
            'selected_gaussian_overlay_4x4': str(out / 'selected_gaussian_overlay_4x4.png'),
        },
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


class MapSourceHairBackendError(RuntimeError):
    """Raised when the source-hair backend cannot bind exactly."""


REFERENCE_SCRIPT = EMMS_DEPENDENCY_SOURCE_ROOT / (
    "emms-scientific-runtime-v1-adbd99b82822467dc326/ems4d/analysis/"
    "build_source_hair_multiview.py"
)
MASK_FUNCTION_NAMES = (
    "source_label_rgb_hair",
    "source_hair_candidate",
)
STAGE_FUNCTION_NAMES = (
    "parse_range",
    "build_args",
    "parse_cam_id",
    "parse_timestep",
    "pick_cam",
    "load_binding",
    "load_parser",
    "parse_hair",
    "alpha_iou",
    "overlay",
    "add_label",
    "save_contact",
    "main",
)


def run(argv: Sequence[str] | None = None) -> int:
    from emma.algorithms.editability.adapters.multiview_dependencies import (
        install_target_helpers,
    )
    from emma.algorithms.editability.adapters.renderer import (
        install_argument_schemas,
        install_checkpoint_loader,
        install_gaussian_render,
    )
    from emma.algorithms.editability.adapters.stage import (
        install_exact_stage,
        load_reference_stage,
        run_stage,
    )
    from emma.algorithms.editability.source import hair_render as native_masks
    from emma.algorithms.editability.source.hair_render import (
        install_source_hair_render_primitives,
    )

    native_stage = sys.modules[__name__]
    detached, reference_path, stage_argv = load_reference_stage(
        argv, REFERENCE_SCRIPT, "_emms_detached_source_hair", MapSourceHairBackendError,
    )
    install_argument_schemas(detached)
    install_checkpoint_loader(detached)
    install_source_hair_render_primitives(detached)
    install_gaussian_render(detached)
    install_target_helpers(detached)
    native_masks.np = detached.np
    native_masks.Path = detached.Path
    for name in MASK_FUNCTION_NAMES:
        function = getattr(native_masks, name)
        if (
            function.__globals__.get("np") is not detached.np
            or function.__globals__.get("Path") is not detached.Path
        ):
            raise MapSourceHairBackendError(
                f"native source-hair dependency mismatch: {name}"
            )
        setattr(detached, name, function)
        if getattr(detached, name) is not function:
            raise MapSourceHairBackendError(
                f"native source-hair function mismatch: {name}"
            )
    dependency_names = (
        "argparse", "json", "ArgumentParser", "Path", "np", "torch", "F", "Image",
        "ImageDraw", "ModelParams", "OptimizationParams", "PipelineParams",
        "FlameGaussianModel", "Scene", "load_checkpoint", "NVDiffRenderer", "render",
        "project_gaussian_centers_to_pixels", "render_current_bound_mesh_alpha",
        "fit_max_side", "largest_connected_component", "rasterize_face_ids",
        "resolve_parser_model", "source_label_rgb_hair", "source_hair_candidate",
    )
    install_exact_stage(
        native=native_stage,
        detached=detached,
        function_names=STAGE_FUNCTION_NAMES,
        dependency_names=dependency_names,
        error_type=MapSourceHairBackendError,
    )
    return run_stage(detached.main, reference_path, stage_argv)

if __name__ == "__main__":
    raise SystemExit(run())
