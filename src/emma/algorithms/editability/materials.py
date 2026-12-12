"""Classify source Gaussians using FLAME semantics and material labels."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from utils.sh_utils import SH2RGB

from emma.optimization.settings import SOURCE_PRIORS

FINE_NAMES = [
    "eye_left",
    "eye_right",
    "eyelid_left",
    "eyelid_right",
    "eye_center",
    "lip_upper_outer",
    "lip_lower_outer",
    "lip_inner",
    "lips_main",
    "nose",
    "forehead",
    "ear_left",
    "ear_right",
    "ear_center",
    "neck_upper",
    "neck_lower",
    "neck_base",
    "neck",
    "scalp",
    "hair",
    "face_rest",
    "teeth",
]


@torch.no_grad()
def canonical_fine_face_labels(model) -> np.ndarray:
    """Return the runtime FLAME fine taxonomy with teeth split explicitly."""
    model.init_template_segmentation_from_flame_mask()

    runtime_names = list(model.seg_names)
    expected_names = FINE_NAMES[:-1]
    if runtime_names != expected_names:
        raise RuntimeError(
            f"Runtime FLAME taxonomy changed: expected {expected_names}, got {runtime_names}"
        )

    runtime_faces = model.flame_model.faces.detach().long().cpu().numpy().astype(np.int64)
    faces = model.faces.squeeze(0).detach().cpu().numpy()
    if runtime_faces.shape != faces.shape or not np.array_equal(runtime_faces, faces):
        raise RuntimeError("Checkpoint FLAME topology does not match the runtime semantic face table")

    face_fine = model.seg_face_labels.detach().long().cpu().numpy().astype(np.int64).copy()
    teeth_mask = model.flame_model.teeth_mask.detach().bool().cpu().numpy()
    if teeth_mask.shape[0] != face_fine.shape[0] or not teeth_mask.any():
        raise RuntimeError("Runtime FLAME teeth face mask is missing or incompatible")
    face_fine[teeth_mask] = FINE_NAMES.index("teeth")
    return face_fine


class SourceMaterials(NamedTuple):
    binding: np.ndarray
    fine: np.ndarray
    material: np.ndarray
    luminance: np.ndarray
    saturation: np.ndarray


@torch.no_grad()
def source_materials(gaussians, distribution_dir: Path) -> SourceMaterials:
    """Use the restored model, with its local coordinates and unactivated scales."""
    binding = gaussians.binding.long().cpu().numpy()
    xyz = gaussians._xyz.float().cpu().numpy()
    scales = gaussians._scaling.float().cpu().numpy()
    opacity = gaussians._opacity.cpu().sigmoid().float().flatten().numpy().clip(0, 1)
    dc = gaussians._features_dc.cpu().reshape(-1, 3)
    rgb = SH2RGB(dc).float().numpy().clip(0, 1)
    n = binding.size
    if any(x.shape != (n, 3) for x in (xyz, scales, rgb)) or opacity.shape != (n,) or binding.shape != (n,):
        raise RuntimeError("Source Gaussian attributes and bindings do not match")

    face_fine = canonical_fine_face_labels(gaussians)
    fine = np.full(binding.shape, FINE_NAMES.index("face_rest"), np.int64)
    valid = (binding >= 0) & (binding < face_fine.size)
    fine[valid] = face_fine[binding[valid]]
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    peak = rgb.max(axis=1)
    sat = (peak - rgb.min(axis=1)) / np.maximum(peak, 1e-6)
    material = classify_material(fine, lum, sat)
    build_distribution_prior(binding, xyz, rgb, opacity, scales, distribution_dir)
    return SourceMaterials(binding, fine, material, lum, sat)


SKIN_FACE = 0
SKIN_NECK = 1
SKIN_EAR = 2
HAIR_LIKE = 3
EYE_PRESERVE = 4
MOUTH_PRESERVE = 5
TEETH_PRESERVE = 6


def dark_hair(lum, sat):
    return (lum < 0.34) | ((lum < 0.42) & (sat > 0.18))


def classify_material(fine, lum, sat) -> np.ndarray:
    material = np.full(fine.shape, SKIN_FACE, np.int64)
    material[np.isin(fine, [14, 15, 16, 17])] = SKIN_NECK
    material[np.isin(fine, [11, 12, 13])] = SKIN_EAR
    material[np.isin(fine, [0, 1, 2, 3, 4])] = EYE_PRESERVE
    material[np.isin(fine, [5, 6, 7, 8])] = MOUTH_PRESERVE
    material[fine == 21] = TEETH_PRESERVE

    hair_mask = np.isin(fine, [18, 19]) | ((fine == 20) & dark_hair(lum, sat))
    material[hair_mask] = HAIR_LIKE
    return material


def build_distribution_prior(binding, xyz, rgb, opacity, log_scale_axes, distribution_dir: Path) -> None:
    """Measure local position and color relative to the mean of each bound face."""
    log_scale = log_scale_axes.mean(axis=1)
    valid = binding >= 0
    ids = binding[valid]
    xyz_face_residual = np.zeros_like(xyz)
    color_dev = np.zeros_like(opacity)
    if ids.size:
        counts = np.maximum(np.bincount(ids).astype(np.float32), 1.0)
        values = np.column_stack((xyz, rgb))
        sums = [np.bincount(ids, weights=column) for column in values[valid].T]
        means = np.column_stack(sums).astype(np.float32) / counts[:, None]
        xyz_face_residual[valid] = xyz[valid] - means[ids, :3]
        # Unbound colors use face zero as in the original appearance prior.
        color_dev = np.linalg.norm(rgb - means[binding.clip(min=0), 3:], axis=1)
    finite = np.isfinite(color_dev) & np.isfinite(opacity) & np.isfinite(log_scale)
    priors = {
        "weight": finite,
        "color_dev": color_dev,
        "opacity": opacity,
        "log_scale": log_scale,
        "log_scale_axes": log_scale_axes,
        "xyz_face_residual": xyz_face_residual,
    }
    distribution_dir.mkdir(parents=True, exist_ok=True)
    for name, filename in SOURCE_PRIORS.items():
        np.save(distribution_dir / filename, priors[name].astype(np.float32))
