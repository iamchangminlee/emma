"""Source-hair multiview stage functions."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from emma.algorithms.morphing.optimizer.rig.checkpoint import load_binding
import torch.nn.functional as F
from PIL import Image


from arguments import ModelParams, OptimizationParams, PipelineParams
from mesh_renderer import NVDiffRenderer
from scene import FlameGaussianModel, Scene

from emma.algorithms.editability.source.hair_render import (
    project_gaussian_centers_to_pixels, render_current_bound_mesh_alpha,
    source_hair_candidate, source_label_rgb_hair,
)
from emma.algorithms.editability.target.hair import (
    load_hair_parser, parse_hair, rasterize_face_ids,
)
from emma.algorithms.morphing.optimizer.rig.checkpoint import load_checkpoint
from emma.rendering.model import render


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


def alpha_iou(face_id: np.ndarray, alpha: np.ndarray) -> float:
    pred = face_id >= 0
    gt = np.asarray(alpha).squeeze() > 0.2
    if gt.shape != pred.shape:
        gt = np.asarray(Image.fromarray((gt.astype(np.uint8) * 255), 'L').resize((pred.shape[1], pred.shape[0]), Image.Resampling.NEAREST)) > 0
    inter = float((pred & gt).sum())
    union = float((pred | gt).sum())
    return inter / max(union, 1.0)


def build_source_hair(checkpoint: Path, source_scene: Path, material_dir: Path, parser_snapshot: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    _args, dataset, opt, pipe = build_args(out, str(checkpoint), str(source_scene))
    gaussians = FlameGaussianModel(dataset.sh_degree, dataset.disable_flame_static_offset, dataset.not_finetune_flame_params)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    load_checkpoint(gaussians, opt, str(checkpoint), different_data=True)
    gaussians.select_mesh_by_timestep(0)
    n = int(gaussians.get_xyz.shape[0])

    processor, parser_model = load_hair_parser(parser_snapshot)
    mesh_renderer = NVDiffRenderer()
    bg = torch.tensor([1.0, 1.0, 1.0], device='cuda')
    binding = load_binding(checkpoint)
    verts = gaussians.verts.detach().squeeze(0).cpu().numpy().astype(np.float32)
    faces = gaussians.faces.detach().squeeze(0).cpu().numpy().astype(np.int32)
    num_faces = int(faces.shape[0])

    id_view_count = torch.zeros(n, device='cuda')
    projected_view_count = torch.zeros(n, device='cuda')
    visible_pixel_count = torch.zeros(n, device='cuda')
    parser_hair_pixel_count = torch.zeros(n, device='cuda')
    face_total = np.zeros((num_faces,), np.float64)
    face_hit = np.zeros((num_faces,), np.float64)

    for cam_id in range(16):
        cam = pick_cam(scene, cam_id, 0)
        pkg = render(cam, gaussians, pipe, bg)
        rgb_t = pkg['render'].detach().float().cpu().clamp(0, 1)
        rgb = rgb_t.permute(1, 2, 0).numpy()
        hair_mask = parse_hair(rgb, processor, parser_model)

        mesh_alpha = render_current_bound_mesh_alpha(mesh_renderer, gaussians, cam, ref=pkg['render']).detach().float().cpu().numpy().squeeze()
        variants = []
        for xf, yf, name in [(False, False, 'xN_yRenderFlip'), (False, True, 'xN_yNoFlip'), (True, False, 'xFlip_yRenderFlip'), (True, True, 'xFlip_yNoFlip')]:
            fid, _ = rasterize_face_ids(verts, faces, cam, xf, yf)
            variants.append((alpha_iou(fid, mesh_alpha), name, fid))
        variants.sort(key=lambda x: x[0], reverse=True)
        _, _, face_id = variants[0]
        valid_face = face_id >= 0
        face_total += np.bincount(face_id[valid_face].reshape(-1), minlength=num_faces).astype(np.float64)
        face_hit += np.bincount(face_id[valid_face & hair_mask].reshape(-1), minlength=num_faces).astype(np.float64)

        id_selected = torch.zeros(n, device='cuda', dtype=torch.bool)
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
        u, v, valid, width, height = project_gaussian_centers_to_pixels(gaussians, cam)
        ui = u.round().long().clamp(0, int(width) - 1)
        vi = v.round().long().clamp(0, int(height) - 1)
        id_view_count += id_selected.float()
        projected_view_count += (valid & final_t[vi, ui]).float()

    id_mask = id_view_count.detach().cpu().numpy() >= 1
    projected_mask = projected_view_count.detach().cpu().numpy() >= 1
    face_score = face_hit / np.maximum(face_total, 1.0)
    face_hair = face_score >= 0.08
    face_idx = np.clip(binding, 0, num_faces - 1)
    mesh_mask = np.zeros((binding.shape[0],), dtype=bool)
    mesh_mask[:] = face_hair[face_idx]
    label_rgb_mask = source_label_rgb_hair(material_dir, n)
    candidate_mask = source_hair_candidate(material_dir, n)
    mesh_mask = mesh_mask[:n]
    final_mask = id_mask | (mesh_mask & label_rgb_mask)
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

    np.save(out / "gaussian_source_hair_candidate.npy", candidate_mask.astype(np.float32))
    np.save(out / "gaussian_source_hair_precision.npy", precision_np.astype(np.float32))
