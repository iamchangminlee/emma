"""Classify source Gaussians using FLAME semantics and material labels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scene.flame_gaussian_model import FlameGaussianModel
from utils.sh_utils import SH2RGB

from emma.algorithms.editability.routes.build import load_human_ga_mesh_zero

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


MATERIAL_LABEL_MODE = "runtime_flame_fine_plus_teeth_v1"
MATERIAL_NAMES = [
    "skin_face", "skin_neck", "skin_ear", "hair_like", "eye_preserve",
    "mouth_preserve", "teeth_preserve", "cloth_like", "unknown",
]


def build_material_labels(checkpoint: Path, source_path: str, material_dir: Path) -> dict:
    arrays = load_checkpoint_arrays(checkpoint)
    binding = arrays["binding"]
    rgb = arrays["rgb"]
    _verts, faces = load_human_ga_mesh_zero(checkpoint, source_path, work_dir=material_dir)
    face_fine = canonical_fine_face_labels(faces)
    fine = np.full((binding.shape[0],), 20, np.int64)
    valid = (binding >= 0) & (binding < face_fine.shape[0])
    fine[valid] = face_fine[binding[valid]]
    material, confidence = classify_material(fine, rgb)

    material_dir.mkdir(parents=True, exist_ok=True)
    np.save(material_dir / "gaussian_fine_flame_label.npy", fine.astype(np.int64))
    np.save(material_dir / "gaussian_material_label.npy", material.astype(np.int64))
    np.save(material_dir / "gaussian_material_confidence.npy", confidence.astype(np.float32))
    np.save(material_dir / "gaussian_dc_rgb.npy", rgb.astype(np.float32))
    onehot = np.eye(len(MATERIAL_NAMES), dtype=np.float32)[np.clip(material, 0, len(MATERIAL_NAMES) - 1)]
    np.savez_compressed(material_dir / "gaussian_material_onehot.npz", onehot=onehot)

    summary = {
        "checkpoint": str(checkpoint),
        "source_path": str(source_path),
        "num_gaussians": int(binding.shape[0]),
        "label_mode": MATERIAL_LABEL_MODE,
        "fine_names": FINE_NAMES,
        "fine_counts": {FINE_NAMES[i]: int((fine == i).sum()) for i in range(len(FINE_NAMES))},
        "material_names": MATERIAL_NAMES,
        "material_counts": {MATERIAL_NAMES[i]: int((material == i).sum()) for i in range(len(MATERIAL_NAMES))},
    }
    (material_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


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
CLOTH_LIKE = 7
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


def classify_material(fine: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fine = fine.reshape(-1).astype(np.int64)
    rgb = rgb.reshape(-1, 3).astype(np.float32)
    n = fine.shape[0]
    material = np.full((n,), UNKNOWN, np.int64)
    confidence = np.full((n,), 0.72, np.float32)
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    sat = (rgb.max(1) - rgb.min(1)) / np.maximum(rgb.max(1), 1e-6)

    material[np.isin(fine, [14, 15, 16, 17])] = SKIN_NECK
    confidence[np.isin(fine, [14, 15, 16, 17])] = 0.88
    material[np.isin(fine, [11, 12, 13])] = SKIN_EAR
    confidence[np.isin(fine, [11, 12, 13])] = 0.92
    material[np.isin(fine, [0, 1, 2, 3, 4])] = EYE_PRESERVE
    confidence[np.isin(fine, [0, 1, 2, 3, 4])] = 0.90
    material[np.isin(fine, [5, 6, 7, 8])] = MOUTH_PRESERVE
    confidence[np.isin(fine, [5, 6, 7, 8])] = 0.88
    material[fine == 21] = TEETH_PRESERVE
    confidence[fine == 21] = 0.96

    hair_mask = np.isin(fine, [18, 19]) | ((fine == 20) & ((lum < 0.34) | ((lum < 0.42) & (sat > 0.18))))
    material[hair_mask] = HAIR_LIKE
    confidence[hair_mask] = 0.85

    skin_face = material == UNKNOWN
    material[skin_face] = SKIN_FACE
    confidence[skin_face] = 0.82
    return material, confidence
