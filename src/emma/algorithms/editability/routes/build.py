"""Qualified base-route stage functions."""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from emma.paths import EMMS_DEPENDENCY_SOURCE_ROOT

MASKS = Path(".")
DEFAULT_CKPT = Path(".")
SOURCE_PATH = ""
LABEL_SPECS = ()
OUTPUT_ROOT = Path(".")
ModelParams = None
OptimizationParams = None
PipelineParams = None
FlameGaussianModel = None
Scene = None
load_checkpoint = None
load_human_ga_mesh = None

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
SOURCE_PRESERVE_WEIGHT = 0.90
SKIN_PRESERVE_CAP = 0.04
SOURCE_HAIR_RGB_WEIGHT = 0.95
INNER_LIP_RGB_WEIGHT = 0.85
TEETH_RGB_WEIGHT = 0.95
SOURCE_ALPHA_WEIGHT = 0.92


def parse_obj(path: Path):
    verts, faces = [], []
    for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        if line.startswith('v '):
            p = line.split()
            verts.append([float(p[1]), float(p[2]), float(p[3])])
        elif line.startswith('f '):
            faces.append([int(tok.split('/')[0]) - 1 for tok in line.split()[1:4]])
    return np.asarray(verts, np.float64), np.asarray(faces, np.int64)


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


def stats(x):
    x = np.asarray(x, np.float32).reshape(-1)
    q = np.quantile(x, [0.5, 0.9, 0.99])
    return {'mean': float(x.mean()), 'median': float(q[0]), 'p90': float(q[1]), 'p99': float(q[2]), 'max': float(x.max())}


def load_binding(checkpoint: Path) -> np.ndarray:
    model_args, _ = torch.load(str(checkpoint), map_location='cpu')
    return model_args[7].detach().long().cpu().numpy()



def load_human_ga_mesh_zero(checkpoint: Path, source_path: str, vhap_param: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    suffix = 'shape_static' if vhap_param is not None else 'zero'
    argv = [
        '--source_path', source_path,
        '--model_path', str(OUTPUT_ROOT / 'tmp' / f'build_base_routes_{suffix}'),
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


def load_material(material_dir: Path, n: int):
    material = np.full((n,), 8, dtype=np.int64)
    fine = np.full((n,), -1, dtype=np.int64)
    rgb = np.zeros((n, 3), dtype=np.float32)
    p = material_dir / 'gaussian_material_label.npy'
    if p.exists():
        arr = np.load(p).reshape(-1).astype(np.int64)
        material[: min(n, arr.size)] = arr[: min(n, arr.size)]
    p = material_dir / 'gaussian_fine_flame_label.npy'
    if p.exists():
        arr = np.load(p).reshape(-1).astype(np.int64)
        fine[: min(n, arr.size)] = arr[: min(n, arr.size)]
    p = material_dir / 'gaussian_dc_rgb.npy'
    if p.exists():
        arr = np.load(p).reshape(-1, 3).astype(np.float32)
        rgb[: min(n, arr.shape[0])] = arr[: min(n, arr.shape[0])]
    return material, fine, rgb


def main() -> None:
    ap = argparse.ArgumentParser(description='Build generic per-Gaussian edit/routing maps from source material labels and target hybrid mesh displacement.')
    ap.add_argument('--character', required=True)
    ap.add_argument('--target-obj', required=True, help='Textured OBJ used for metadata/legacy path. Geometry comes from this OBJ unless --vhap-param is set.')
    ap.add_argument('--vhap-param', default='', help='If set, compute target deformation from GA bound mesh with only VHAP shape/static_offset copied.')
    ap.add_argument('--material-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--checkpoint', default=str(DEFAULT_CKPT))
    ap.add_argument('--source-path', default=SOURCE_PATH, help='GA source dataset/export path used for cameras and source mesh metadata.')
    ap.add_argument('--human-mesh-space', default='t0', choices=['t0', 'zero'], help='Mesh space used for source-target deformation. Use zero for canonicalized target OBJs.')
    ap.add_argument('--tgt-app-min', type=float, default=0.55)
    ap.add_argument('--mesh-rgb-min', dest='tgt_app_min', type=float, help=argparse.SUPPRESS)
    ap.add_argument('--support-gamma', type=float, default=0.75)
    ap.add_argument('--support-gain', type=float, default=1.15)
    ap.add_argument(
        '--disable-add-splat',
        action='store_true',
        help='Do not create add_splat/action_support routes. Used by the head-only paper recipe.',
    )
    ap.add_argument(
        '--hair-preserve-geom-max',
        type=float,
        default=0.30,
        help='Preserve source hair only when its bound target mesh deformation is below this value. Higher-deformation hair is editable, e.g. bald/enlarged-head styles.',
    )
    ap.add_argument(
        '--ignore-cloth',
        action='store_true',
        help='Deprecated compatibility flag. Cloth is removed upstream and is never routed.',
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.vhap_param:
        if args.human_mesh_space != 'zero':
            raise RuntimeError('--vhap-param requires --human-mesh-space zero so deformation is measured in the same neutral GA mesh space')
        human_v, faces = load_human_ga_mesh_zero(Path(args.checkpoint), args.source_path, None)
        target_v, obj_faces = load_human_ga_mesh_zero(Path(args.checkpoint), args.source_path, Path(args.vhap_param))
    else:
        target_v, obj_faces = parse_obj(Path(args.target_obj))
        if args.human_mesh_space == 'zero':
            human_v, faces = load_human_ga_mesh_zero(Path(args.checkpoint), args.source_path)
        else:
            human_v, faces = load_human_ga_mesh()
    human_v = np.asarray(human_v, np.float64)
    target_v = np.asarray(target_v, np.float64)
    if human_v.shape != target_v.shape:
        raise RuntimeError(f'vertex shape mismatch: human={human_v.shape}, target={target_v.shape}')
    if faces.shape != obj_faces.shape:
        raise RuntimeError(f'face shape mismatch: human={faces.shape}, target={obj_faces.shape}')
    binding = load_binding(Path(args.checkpoint))
    n = int(binding.shape[0])
    material, fine, rgb = load_material(Path(args.material_dir), n)

    flabel, names = face_labels(human_v.shape[0], faces)
    lname = np.asarray([names[i] for i in flabel])
    face_delta = np.linalg.norm((target_v - human_v)[faces].mean(axis=1), axis=1).astype(np.float32)
    face_disp = robust01(face_delta, 0.10, 0.985)

    face_edit = np.isin(lname, EDIT_FACE_LABELS)
    tgt_app_min = float(np.clip(args.tgt_app_min, 0.0, 1.0))
    support_gamma = max(float(args.support_gamma), 1e-6)

    # Canonical target-side actions at face level. The method now has only two
    # target responsibilities: geometry and appearance. Direct mesh-RGB and
    # material-RGB optimizer masks are derived aliases of tgt_app downstream.
    face_tgt_geo = np.clip(face_disp * face_edit.astype(np.float32), 0, 1)
    face_tgt_app_seed = np.clip((tgt_app_min + (1.0 - tgt_app_min) * face_disp) * face_edit.astype(np.float32), 0, 1)
    if args.disable_add_splat:
        face_add_splat = np.zeros_like(face_disp, dtype=np.float32)
    else:
        face_add_splat = np.clip(
            (face_disp ** support_gamma) * face_edit.astype(np.float32) * float(args.support_gain),
            0,
            1,
        )
    face_source_boundary_keep = np.zeros_like(face_disp)

    # Project face actions to Gaussians through the mesh binding.
    face_idx = np.clip(binding, 0, face_tgt_geo.size - 1)
    tgt_geo = face_tgt_geo[face_idx]
    tgt_app_seed = face_tgt_app_seed[face_idx]
    add_splat = face_add_splat[face_idx]
    source_boundary_keep = face_source_boundary_keep[face_idx]

    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    sat = (rgb.max(1) - rgb.min(1)) / np.maximum(rgb.max(1), 1e-6)
    true_hair = (material == HAIR_MATERIAL_ID) & ((lum < 0.34) | ((lum < 0.42) & (sat > 0.18)))
    hair_preserve = true_hair & (tgt_geo <= float(args.hair_preserve_geom_max))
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

    source_volume_keep = np.maximum(source_boundary_keep, np.zeros(n, np.float32))
    source_volume_keep[src_pres_region] = np.maximum(source_volume_keep[src_pres_region], SOURCE_ALPHA_WEIGHT)

    tgt_app = np.zeros(n, np.float32)
    tgt_app[target_appearance_region] = np.maximum(tgt_app_seed[target_appearance_region], 0.86)
    tgt_app[src_pres_region] = 0.0

    # Source-preserved regions should not receive target geometry, target
    # appearance, or new support insertion. Cloth is handled only by the
    # upstream source checkpoint pruning step, so no cloth-specific route is
    # assigned here.
    tgt_geo[src_pres_region] = np.minimum(tgt_geo[src_pres_region], 0.03)
    add_splat[src_pres_region] *= 0.05

    active_region = np.maximum.reduce([
        source_color_keep,
        source_volume_keep,
        tgt_app,
        tgt_geo,
    ])
    uncertain_region = np.clip(1.0 - active_region, 0, 1)

    # Derived legacy controls. They are saved for downstream compatibility, but
    # the method should be understood through the canonical action maps above.
    src_pres = np.clip(np.maximum(source_color_keep, source_volume_keep), 0, 1)
    src_structure_keep = src_pres
    source_anchor_edit = np.clip(
        np.maximum(tgt_geo, tgt_app)
        * (1.0 - 0.75 * src_structure_keep),
        0,
        1,
    )

    # Output names keep legacy compatibility with downstream optimizers.
    maps = {
        # Canonical current names.
        'src_pres': src_pres,
                'tgt_geo': tgt_geo,
        'tgt_app': tgt_app,
        'uncertain_region': uncertain_region,

        # Historical optimizer-facing aliases. These names remain so the
        # GaussianAvatar-Editor optimizer does not need to know about the route
        # refactor, but they are all derived from the two canonical target maps.
        'target_geometry_follow': tgt_geo,
        'target_appearance_apply': tgt_app,
        'mesh_geometry': tgt_geo,
        'mesh_rgb': tgt_app,
        'source_anchor_edit': source_anchor_edit,
        'material_rgb': tgt_app,
        'source_alpha_preserve': source_volume_keep,
        'source_volume_preserve': source_volume_keep,
        'surf_cover': source_volume_keep,
        'appearance_edit': tgt_app,
        'effective_skin': target_appearance_region.astype(np.float32),
        'hair': hair_preserve.astype(np.float32),
        'hair2skin': hair_edit.astype(np.float32),
        'skin_to_hair': np.zeros(n, np.float32),
        'material_tone_weight': np.zeros(n, np.float32),
        'target_material_mask': tgt_app,

        # Distribution-shift action maps consumed by
        # build_target_distribution.py.
        'action_target_mean_rgb': tgt_app,
        'action_target_distribution': tgt_app,
        'action_source_luma_residual': np.clip(tgt_app * (1.0 - src_pres), 0, 1),
        'action_source_chroma_residual': np.clip(tgt_app * (1.0 - src_pres), 0, 1),
        'action_source_rgb': src_pres,
        'action_source_alpha': source_volume_keep,
        'action_opacity_distribution': source_volume_keep,
        'action_scale_distribution': np.clip(np.maximum(source_volume_keep, tgt_geo), 0, 1),
        'action_mesh_geometry': tgt_geo,
        'action_uncertain': uncertain_region,
    }
    if not args.disable_add_splat:
        maps['add_splat'] = add_splat
        maps['action_support'] = add_splat
    for key, val in maps.items():
        np.save(out_dir / f'gaussian_{key}.npy', np.clip(val, 0, 1).astype(np.float32))

    policy = (
        'head-only: edit target-displaced face/head/neck/ears/eye-surround; '
        'preserve only true dark hair, inner mouth, and teeth. '
        'Cloth is removed upstream and not routed.'
    )
    summary = {
        'character': args.character,
        'checkpoint': str(args.checkpoint),
        'target_obj': str(args.target_obj),
        'vhap_param': str(args.vhap_param),
        'shape_static_only': bool(args.vhap_param),
        'material_dir': str(args.material_dir),
        'human_mesh_space': args.human_mesh_space,
        'out_dir': str(out_dir),
        'num_gaussians': n,
        'hyperparameters': {
            'tgt_app_min': tgt_app_min,
            'support_gamma': support_gamma,
            'support_gain': float(args.support_gain),
            'add_splat_enabled': not args.disable_add_splat,
            'hair_preserve_geom_max': float(args.hair_preserve_geom_max),
        },
        'policy': policy,
        'counts': {
            'true_hair': int(true_hair.sum()),
            'hair_preserve': int(hair_preserve.sum()),
            'hair_edit': int(hair_edit.sum()),
            'lip_inner': int(lip_inner.sum()),
            'teeth': int(teeth.sum()),
            'eye_or_brow_to_edit': int(eye_or_brow.sum()),
            'src_pres_region': int(src_pres_region.sum()),
            'target_appearance_region': int(target_appearance_region.sum()),
            'uncertain_region_hi05': int((uncertain_region > 0.5).sum()),
        },
        'maps': {key: stats(val) for key, val in maps.items()},
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


class MapBaseRouteBackendError(RuntimeError):
    """Raised when the base-route backend cannot bind exactly."""


REFERENCE_SCRIPT = EMMS_DEPENDENCY_SOURCE_ROOT / (
    "emms-scientific-runtime-v1-adbd99b82822467dc326/ems4d/tools/"
    "build_base_routes.py"
)
FUNCTION_NAMES = (
    "parse_obj",
    "robust01",
    "load_mask_dict",
    "face_labels",
    "stats",
    "load_binding",
    "load_human_ga_mesh_zero",
    "load_material",
    "main",
)


def run(argv: Sequence[str] | None = None) -> int:
    from emma.algorithms.editability.adapters.stage import (
        install_exact_stage,
        load_reference_stage,
        run_stage,
    )

    native_stage = sys.modules[__name__]
    detached, reference_path, stage_argv = load_reference_stage(
        argv, REFERENCE_SCRIPT, "_emms_detached_base_route", MapBaseRouteBackendError,
    )
    dependency_names = (
        "argparse", "json", "pickle", "shutil", "ArgumentParser", "Counter", "Path", "np",
        "torch", "MASKS", "DEFAULT_CKPT", "SOURCE_PATH", "EDIT_FACE_LABELS",
        "SKIN_MATERIAL_IDS", "HAIR_MATERIAL_ID", "EYE_OR_BROW_MATERIAL_ID",
        "TEETH_MATERIAL_ID", "INNER_LIP_FINE_ID", "SOURCE_HAIR_RGB_WEIGHT",
        "INNER_LIP_RGB_WEIGHT", "TEETH_RGB_WEIGHT", "SOURCE_ALPHA_WEIGHT", "LABEL_SPECS",
        "OUTPUT_ROOT", "ModelParams", "OptimizationParams", "PipelineParams",
        "FlameGaussianModel", "Scene", "load_checkpoint", "load_human_ga_mesh",
    )
    functions = install_exact_stage(
        native=native_stage,
        detached=detached,
        function_names=FUNCTION_NAMES,
        dependency_names=dependency_names,
        error_type=MapBaseRouteBackendError,
    )
    return run_stage(functions["main"], reference_path, stage_argv)

if __name__ == "__main__":
    raise SystemExit(run())
