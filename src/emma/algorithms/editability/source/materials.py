"""Classify source Gaussians using FLAME semantics and material labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scene.flame_gaussian_model import FlameGaussianModel
from utils.sh_utils import SH2RGB

from emma.algorithms.editability.routes.build import load_human_ga_mesh_zero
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
def canonical_fine_face_labels(faces: np.ndarray) -> np.ndarray:
    """Return the runtime FLAME fine taxonomy with teeth split explicitly."""
    model = FlameGaussianModel(3)
    model.faces = model.flame_model.faces
    model.init_template_segmentation_from_flame_mask()

    runtime_names = list(model.seg_names)
    expected_names = FINE_NAMES[:-1]
    if runtime_names != expected_names:
        raise RuntimeError(
            f"Runtime FLAME taxonomy changed: expected {expected_names}, got {runtime_names}"
        )

    runtime_faces = model.flame_model.faces.detach().long().cpu().numpy().astype(np.int64)
    faces = np.asarray(faces, dtype=np.int64)
    if runtime_faces.shape != faces.shape or not np.array_equal(runtime_faces, faces):
        raise RuntimeError("Checkpoint FLAME topology does not match the runtime semantic face table")

    face_fine = model.seg_face_labels.detach().long().cpu().numpy().astype(np.int64).copy()
    teeth_mask = model.flame_model.teeth_mask.detach().bool().cpu().numpy()
    if teeth_mask.shape[0] != face_fine.shape[0] or not teeth_mask.any():
        raise RuntimeError("Runtime FLAME teeth face mask is missing or incompatible")
    face_fine[teeth_mask] = FINE_NAMES.index("teeth")
    return face_fine


def build_source_assets(checkpoint: Path, source_scene: Path, material_dir: Path, distribution_dir: Path) -> None:
    """Extract labels and regularization priors from one checkpoint load."""
    arrays = load_checkpoint_arrays(checkpoint)
    binding = arrays["binding"]
    rgb = arrays["rgb"]
    _vertices, faces = load_human_ga_mesh_zero(checkpoint, str(source_scene), work_dir=material_dir)
    face_fine = canonical_fine_face_labels(faces)
    fine = np.full(binding.shape, 20, np.int64)
    valid = (binding >= 0) & (binding < face_fine.size)
    fine[valid] = face_fine[binding[valid]]

    material_dir.mkdir(parents=True, exist_ok=True)
    np.save(material_dir / "gaussian_fine_flame_label.npy", fine)
    np.save(material_dir / "gaussian_material_label.npy", classify_material(fine, rgb))
    np.save(material_dir / "gaussian_dc_rgb.npy", rgb)
    build_distribution_prior(arrays, distribution_dir)


def load_checkpoint_arrays(path: Path) -> dict[str, np.ndarray]:
    params, iteration = torch.load(str(path), map_location="cpu")
    xyz = params[1].detach().float().cpu().numpy().astype(np.float32)
    fdc = params[2]
    sh = fdc[:, 0, :] if fdc.ndim == 3 else fdc
    rgb = SH2RGB(sh).detach().float().cpu().numpy().clip(0.0, 1.0).astype(np.float32)
    opacity = torch.sigmoid(params[6]).detach().float().view(-1).cpu().numpy().clip(0.0, 1.0).astype(np.float32)
    log_scale_axes = params[4].detach().float().cpu().numpy().astype(np.float32)
    log_scale = log_scale_axes.mean(axis=1).astype(np.float32)
    binding = params[7].detach().long().cpu().numpy().astype(np.int64)
    arrays = {
        "iteration": int(iteration),
        "xyz": xyz,
        "rgb": rgb,
        "opacity": opacity,
        "log_scale": log_scale,
        "log_scale_axes": log_scale_axes,
        "binding": binding,
    }
    cardinalities = {
        name: int(value.shape[0])
        for name, value in arrays.items()
        if isinstance(value, np.ndarray)
    }
    if len(set(cardinalities.values())) != 1:
        raise RuntimeError(
            f"Checkpoint Gaussian cardinality mismatch for {path}: {cardinalities}"
        )
    return arrays


SKIN_FACE = 0
SKIN_NECK = 1
SKIN_EAR = 2
HAIR_LIKE = 3
EYE_PRESERVE = 4
MOUTH_PRESERVE = 5
TEETH_PRESERVE = 6
UNKNOWN = 8


def per_face_deviation(values: np.ndarray, binding: np.ndarray) -> np.ndarray:
    values = np.asarray(values, np.float32)
    if values.ndim == 1:
        values_2d = values[:, None]
    else:
        values_2d = values.reshape(values.shape[0], -1)
    binding = np.asarray(binding, np.int64).reshape(-1)
    if values_2d.shape[0] != binding.shape[0]:
        raise ValueError(
            f"values N={values_2d.shape[0]} does not match binding N={binding.shape[0]}"
        )
    n = values_2d.shape[0]
    out = np.zeros((values_2d.shape[0],), np.float32)
    if n == 0:
        return out
    valid = binding[:n] >= 0
    if not valid.any():
        return out
    max_face = int(binding[:n][valid].max()) + 1
    counts = np.bincount(binding[:n][valid], minlength=max_face).astype(np.float32)
    means = np.zeros((max_face, values_2d.shape[1]), np.float32)
    for c in range(values_2d.shape[1]):
        sums = np.bincount(binding[:n][valid], weights=values_2d[:n, c][valid], minlength=max_face).astype(np.float32)
        means[:, c] = sums / np.maximum(counts, 1.0)
    diff = values_2d[:n] - means[np.clip(binding[:n], 0, max_face - 1)]
    out[:n] = np.linalg.norm(diff, axis=1).astype(np.float32)
    return out


def per_face_residual(values: np.ndarray, binding: np.ndarray) -> np.ndarray:
    values = np.asarray(values, np.float32).reshape(-1, 3)
    binding = np.asarray(binding, np.int64).reshape(-1)
    if values.shape[0] != binding.shape[0]:
        raise ValueError(
            f"values N={values.shape[0]} does not match binding N={binding.shape[0]}"
        )
    n = values.shape[0]
    out = np.zeros_like(values, dtype=np.float32)
    if n == 0:
        return out
    valid = binding[:n] >= 0
    if not valid.any():
        return out
    max_face = int(binding[:n][valid].max()) + 1
    counts = np.bincount(binding[:n][valid], minlength=max_face).astype(np.float32)
    means = np.zeros((max_face, 3), np.float32)
    for axis in range(3):
        sums = np.bincount(
            binding[:n][valid], weights=values[:n, axis][valid], minlength=max_face
        ).astype(np.float32)
        means[:, axis] = sums / np.maximum(counts, 1.0)
    valid_indices = np.flatnonzero(valid)
    out[valid_indices] = values[valid_indices] - means[binding[valid_indices]]
    return out


def classify_material(fine: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    fine = fine.reshape(-1).astype(np.int64)
    rgb = rgb.reshape(-1, 3).astype(np.float32)
    n = fine.shape[0]
    material = np.full((n,), UNKNOWN, np.int64)
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    sat = (rgb.max(1) - rgb.min(1)) / np.maximum(rgb.max(1), 1e-6)

    material[np.isin(fine, [14, 15, 16, 17])] = SKIN_NECK
    material[np.isin(fine, [11, 12, 13])] = SKIN_EAR
    material[np.isin(fine, [0, 1, 2, 3, 4])] = EYE_PRESERVE
    material[np.isin(fine, [5, 6, 7, 8])] = MOUTH_PRESERVE
    material[fine == 21] = TEETH_PRESERVE

    hair_mask = np.isin(fine, [18, 19]) | ((fine == 20) & ((lum < 0.34) | ((lum < 0.42) & (sat > 0.18))))
    material[hair_mask] = HAIR_LIKE

    skin_face = material == UNKNOWN
    material[skin_face] = SKIN_FACE
    return material


def build_distribution_prior(arrays: dict[str, np.ndarray], distribution_dir: Path) -> None:
    xyz = arrays["xyz"]
    rgb = arrays["rgb"]
    opacity = arrays["opacity"]
    log_scale = arrays["log_scale"]
    log_scale_axes = arrays["log_scale_axes"]
    binding = arrays["binding"]
    xyz_face_residual = per_face_residual(xyz, binding)
    color_dev = per_face_deviation(rgb, binding)
    luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    saturation = (rgb.max(1) - rgb.min(1)).clip(0.0, 1.0)
    bright_low_op = (luma * (1.0 - opacity)).clip(0.0, 1.0)
    gray_low_op = ((1.0 - saturation) * luma * (1.0 - opacity)).clip(0.0, 1.0)

    finite = np.isfinite(color_dev) & np.isfinite(opacity) & np.isfinite(log_scale)
    priors = {
        "weight": finite,
        "color_dev": color_dev,
        "opacity": opacity,
        "log_scale": log_scale,
        "log_scale_axes": log_scale_axes,
        "xyz_face_residual": xyz_face_residual,
        "bright_low_op": bright_low_op,
        "gray_low_op": gray_low_op,
    }
    distribution_dir.mkdir(parents=True, exist_ok=True)
    for name, filename in SOURCE_PRIORS.items():
        np.save(distribution_dir / filename, priors[name].astype(np.float32))
