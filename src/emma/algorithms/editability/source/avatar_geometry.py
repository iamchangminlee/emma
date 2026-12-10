"""NumPy primitives for source-avatar map construction."""

from __future__ import annotations

import numpy as np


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


__all__ = ["classify_material", "per_face_deviation", "per_face_residual"]
