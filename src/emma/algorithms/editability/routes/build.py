"""Compute the initial editability maps on the source FLAME binding."""

from __future__ import annotations

import pickle
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from emma.algorithms.morphing.optimizer.rig.checkpoint import load_binding


from arguments import ModelParams, OptimizationParams, PipelineParams
from scene import FlameGaussianModel, Scene

from emma.algorithms.morphing.optimizer.rig.checkpoint import load_checkpoint
from emma.runtime.gpu import SCIENTIFIC_RUNTIME

MASKS = SCIENTIFIC_RUNTIME / "third_party/GaussianAvatar-Editor/flame_model/assets/flame/FLAME_masks.pkl"


LABEL_SPECS = [
    ("left_ear", ["left_ear"]),
    ("right_ear", ["right_ear"]),
    ("left_eye", ["left_eye_region", "left_eyeball"]),
    ("right_eye", ["right_eye_region", "right_eyeball"]),
    ("lips", ["lips"]),
    ("nose", ["nose"]),
    ("forehead", ["forehead"]),
    ("neck", ["neck"]),
    ("scalp", ["scalp"]),
    ("boundary", ["boundary"]),
    ("face_rest", ["face"]),
]

EDIT_FACE_LABELS = [
    "left_ear",
    "right_ear",
    "left_eye",
    "right_eye",
    "lips",
    "nose",
    "forehead",
    "neck",
    "scalp",
    "face_rest",
]
SKIN_MATERIAL_IDS = [0, 1, 2]
HAIR_MATERIAL_ID = 3
EYE_OR_BROW_MATERIAL_ID = 4
TEETH_MATERIAL_ID = 6
INNER_LIP_FINE_ID = 7
SOURCE_HAIR_RGB_WEIGHT = 0.95
INNER_LIP_RGB_WEIGHT = 0.85
TEETH_RGB_WEIGHT = 0.95
SOURCE_ALPHA_WEIGHT = 0.92


class InitialEditability(NamedTuple):
    target_geometry: np.ndarray
    target_appearance: np.ndarray
    source_volume: np.ndarray
    uncertainty: np.ndarray
    preserve_material: np.ndarray


def robust01(x, qlo=0.10, qhi=0.97):
    x = np.asarray(x, np.float32)
    vals = x[np.isfinite(x)]
    if vals.size == 0:
        return np.zeros_like(x, np.float32)
    lo = float(np.quantile(vals, qlo))
    hi = float(np.quantile(vals, qhi))
    if hi <= lo + 1e-8:
        return np.zeros_like(x, np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def load_mask_dict(path: Path):
    with open(path, 'rb') as f:
        return pickle.load(f, encoding='latin1')


def face_labels(num_verts: int, faces: np.ndarray):
    masks = load_mask_dict(MASKS)
    names = [name for name, _ in LABEL_SPECS]
    labels = np.full((num_verts,), -1, dtype=np.int64)
    for label_id, (_name, region_names) in enumerate(LABEL_SPECS):
        vids = []
        for region_name in region_names:
            if region_name in masks:
                arr = np.asarray(masks[region_name], dtype=np.int64)
                arr = arr[(arr >= 0) & (arr < num_verts)]
                vids.append(arr)
        if vids:
            vids = np.unique(np.concatenate(vids))
            labels[vids[labels[vids] < 0]] = label_id
    labels[labels < 0] = names.index('face_rest')
    out = np.empty((faces.shape[0],), dtype=np.int64)
    for i, tri in enumerate(faces):
        out[i] = Counter(labels[tri].tolist()).most_common(1)[0][0]
    return out, names


def load_human_ga_mesh_zero(checkpoint: Path, source_path: str, vhap_param: Path | None = None, *, work_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    PipelineParams(parser)
    suffix = 'shape_static' if vhap_param is not None else 'zero'
    argv = [
        '--source_path', source_path,
        '--model_path', str(work_dir / f'build_base_routes_{suffix}'),
        '--white_background',
        '--eval',
        '--bind_to_mesh',
    ]
    args = parser.parse_args(argv)
    Path(args.model_path).mkdir(parents=True, exist_ok=True)
    dataset = lp.extract(args)
    opt = op.extract(args)
    gaussians = FlameGaussianModel(dataset.sh_degree, dataset.disable_flame_static_offset, dataset.not_finetune_flame_params)
    _scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    load_checkpoint(gaussians, opt, str(checkpoint), different_data=True)
    with torch.no_grad():
        for key in ('translation', 'rotation', 'neck_pose', 'jaw_pose', 'eyes_pose', 'expr', 'dynamic_offset'):
            if key in gaussians.flame_param:
                gaussians.flame_param[key].zero_()
        if vhap_param is not None:
            data = np.load(vhap_param)
            for key in ('shape', 'static_offset'):
                if key not in data or key not in gaussians.flame_param:
                    continue
                target = gaussians.flame_param[key]
                value = torch.from_numpy(data[key]).to(device=target.device, dtype=target.dtype)
                if value.dim() == target.dim() and value.shape[0] == 1:
                    value = value[0]
                if value.dim() == target.dim() - 1:
                    if tuple(value.shape) != tuple(target.shape[1:]):
                        raise RuntimeError(f'{key} shape mismatch: npz {tuple(value.shape)} vs target {tuple(target.shape[1:])}')
                    gaussians.flame_param[key] = value.unsqueeze(0).expand(target.shape[0], *value.shape).clone()
                elif value.shape == target.shape:
                    gaussians.flame_param[key] = value.clone()
                else:
                    raise RuntimeError(f'{key} shape mismatch: npz {tuple(value.shape)} vs target {tuple(target.shape)}')
        gaussians.select_mesh_by_timestep(0)
    verts = gaussians.verts.detach().squeeze(0).cpu().numpy().astype(np.float64)
    faces = gaussians.faces.detach().squeeze(0).cpu().numpy().astype(np.int64)
    return verts, faces


def initial_maps(checkpoint: Path, source_scene: Path, target_param: Path, material_dir: Path, work_dir: Path) -> InitialEditability:
    """Measure neutral FLAME deformation and project the initial maps to Gaussians."""
    human_v, faces = load_human_ga_mesh_zero(checkpoint, str(source_scene), work_dir=work_dir)
    target_v, target_faces = load_human_ga_mesh_zero(checkpoint, str(source_scene), target_param, work_dir=work_dir)
    if human_v.shape != target_v.shape or not np.array_equal(faces, target_faces):
        raise RuntimeError("Source and target must share the same FLAME mesh topology")

    binding = load_binding(checkpoint)
    n = binding.size
    material = np.load(material_dir / "gaussian_material_label.npy")
    fine = np.load(material_dir / "gaussian_fine_flame_label.npy")
    rgb = np.load(material_dir / "gaussian_dc_rgb.npy")
    if material.shape != (n,) or fine.shape != (n,) or rgb.shape != (n, 3):
        raise RuntimeError(f"Source material arrays do not match the {n} checkpoint Gaussians")

    flabel, names = face_labels(human_v.shape[0], faces)
    lname = np.asarray([names[i] for i in flabel])
    face_delta = np.linalg.norm((target_v - human_v)[faces].mean(axis=1), axis=1).astype(np.float32)
    face_disp = robust01(face_delta, 0.10, 0.985)

    face_edit = np.isin(lname, EDIT_FACE_LABELS)
    tgt_app_min = 0.55

    # Canonical target-side actions at face level. The method now has only two
    # target responsibilities: geometry and appearance.
    face_tgt_geo = np.clip(face_disp * face_edit.astype(np.float32), 0, 1)
    face_tgt_app_seed = np.clip((tgt_app_min + (1.0 - tgt_app_min) * face_disp) * face_edit.astype(np.float32), 0, 1)
    # Project face actions to Gaussians through the mesh binding.
    face_idx = np.clip(binding, 0, face_tgt_geo.size - 1)
    tgt_geo = face_tgt_geo[face_idx]
    tgt_app_seed = face_tgt_app_seed[face_idx]

    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    sat = (rgb.max(1) - rgb.min(1)) / np.maximum(rgb.max(1), 1e-6)
    true_hair = (material == HAIR_MATERIAL_ID) & ((lum < 0.34) | ((lum < 0.42) & (sat > 0.18)))
    hair_preserve = true_hair & (tgt_geo <= 0.30)
    hair_edit = true_hair & ~hair_preserve
    # Preserve only source regions that are reliable across character edits.
    # The broad eye/eyebrow material label is intentionally not preserved,
    # because it also covers eyelids, eyebrow, and nearby forehead regions.
    lip_inner = fine == INNER_LIP_FINE_ID
    teeth = material == TEETH_MATERIAL_ID
    eye_or_brow = material == EYE_OR_BROW_MATERIAL_ID
    src_pres_region = hair_preserve | lip_inner | teeth

    # Target appearance is not simply "not source preserve". It means the
    # Gaussian has enough material/mesh evidence to receive target appearance
    # supervision. Everything else becomes uncertain/cleanup territory.
    target_appearance_region = (
        np.isin(material, SKIN_MATERIAL_IDS)
        | eye_or_brow
        | hair_edit
        | ((fine >= 0) & ~src_pres_region & (tgt_app_seed > 0.05))
    )

    source_color_keep = np.zeros(n, np.float32)
    source_color_keep[hair_preserve] = SOURCE_HAIR_RGB_WEIGHT
    source_color_keep[lip_inner] = INNER_LIP_RGB_WEIGHT
    source_color_keep[teeth] = TEETH_RGB_WEIGHT

    source_volume_keep = np.zeros(n, np.float32)
    source_volume_keep[src_pres_region] = SOURCE_ALPHA_WEIGHT

    tgt_app = np.zeros(n, np.float32)
    tgt_app[target_appearance_region] = np.maximum(tgt_app_seed[target_appearance_region], 0.86)
    tgt_app[src_pres_region] = 0.0

    # Source-preserved regions should not receive target geometry, target
    # appearance, or new support insertion. Cloth is handled only by the
    # upstream source checkpoint pruning step, so no cloth-specific route is
    # assigned here.
    tgt_geo[src_pres_region] = np.minimum(tgt_geo[src_pres_region], 0.03)

    active_region = np.maximum.reduce([
        source_color_keep,
        source_volume_keep,
        tgt_app,
        tgt_geo,
    ])
    uncertain_region = np.clip(1.0 - active_region, 0, 1)
    return InitialEditability(
        target_geometry=tgt_geo,
        target_appearance=tgt_app,
        source_volume=source_volume_keep,
        uncertainty=uncertain_region,
        preserve_material=(fine == INNER_LIP_FINE_ID) | (fine == 21),
    )
