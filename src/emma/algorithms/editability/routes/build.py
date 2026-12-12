"""Compute the initial editability maps on the source FLAME binding."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from emma.algorithms.editability.materials import (
    EYE_PRESERVE, HAIR_LIKE, SKIN_EAR, SKIN_FACE, SKIN_NECK, TEETH_PRESERVE, SourceMaterials, dark_hair,
)
from emma.rendering.flame import replace_flame_shape_static_from_npz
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


def editable_faces(num_verts: int, faces: np.ndarray) -> np.ndarray:
    """Exclude boundary triangles by majority vote, resolving ties in vertex order."""
    with MASKS.open("rb") as stream:
        masks = pickle.load(stream, encoding="latin1")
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
    first, second, third = labels[faces].T
    return np.where(second == third, second, first) != names.index("boundary")


@torch.no_grad()
def neutral_meshes(gaussians, target_param: Path):
    """Capture the neutral source before fitting the target on the same FLAME topology."""
    params = gaussians.flame_param
    for key in ("translation", "rotation", "neck_pose", "jaw_pose", "eyes_pose", "expr", "dynamic_offset"):
        if key in params:
            params[key].zero_()
    gaussians.select_mesh_by_timestep(0)
    source = gaussians.verts.squeeze(0).cpu().numpy().astype(np.float64)
    faces = gaussians.faces.squeeze(0).cpu().numpy().astype(np.int64)

    # Leave the avatar in the fitted neutral state for the target hair projection.
    replace_flame_shape_static_from_npz(gaussians, target_param)
    target = gaussians.verts.squeeze(0).cpu().numpy().astype(np.float64)
    if source.shape != target.shape or not np.array_equal(faces, gaussians.faces.squeeze(0).cpu().numpy()):
        raise RuntimeError("Source and target must share the same FLAME mesh topology")
    return source, target, faces


def initial_maps(human_v, target_v, faces, source: SourceMaterials) -> InitialEditability:
    """Measure neutral FLAME deformation and project the initial maps to Gaussians."""
    binding, fine, material = source.binding, source.fine, source.material
    n = binding.size
    face_edit = editable_faces(len(human_v), faces)
    face_delta = np.linalg.norm((target_v - human_v)[faces].mean(axis=1), axis=1).astype(np.float32)
    face_disp = robust01(face_delta, 0.10, 0.985)

    tgt_app_min = 0.55
    face_tgt_geo = np.clip(face_disp * face_edit.astype(np.float32), 0, 1)
    face_tgt_app_seed = np.clip((tgt_app_min + (1.0 - tgt_app_min) * face_disp) * face_edit.astype(np.float32), 0, 1)
    # Project face actions to Gaussians through the mesh binding.
    face_idx = np.clip(binding, 0, face_tgt_geo.size - 1)
    tgt_geo = face_tgt_geo[face_idx]
    tgt_app_seed = face_tgt_app_seed[face_idx]

    true_hair = (material == HAIR_LIKE) & dark_hair(source.luminance, source.saturation)
    hair_preserve = true_hair & (tgt_geo <= 0.30)
    hair_edit = true_hair & ~hair_preserve
    # Preserve only source regions that are reliable across character edits.
    # The broad eye/eyebrow material label is intentionally not preserved,
    # because it also covers eyelids, eyebrow, and nearby forehead regions.
    lip_inner = fine == INNER_LIP_FINE_ID
    teeth = material == TEETH_PRESERVE
    eye_or_brow = material == EYE_PRESERVE
    src_pres_region = hair_preserve | lip_inner | teeth

    # Target appearance is not simply "not source preserve". It means the
    # Gaussian has enough material/mesh evidence to receive target appearance
    # supervision. Everything else becomes uncertain/cleanup territory.
    target_appearance_region = (
        np.isin(material, [SKIN_FACE, SKIN_NECK, SKIN_EAR])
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
        preserve_material=lip_inner | teeth,
    )
