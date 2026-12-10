"""Source-side hair mask primitives."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def source_label_rgb_hair(material_dir: Path, n: int) -> np.ndarray:
    fine = np.load(material_dir / 'gaussian_fine_flame_label.npy').reshape(-1).astype(np.int64)
    rgb = np.load(material_dir / 'gaussian_dc_rgb.npy').reshape(-1, 3).astype(np.float32)
    out = np.zeros((n,), dtype=bool)
    m = min(n, fine.shape[0], rgb.shape[0])
    lum = 0.299 * rgb[:m, 0] + 0.587 * rgb[:m, 1] + 0.114 * rgb[:m, 2]
    sat = (rgb[:m].max(1) - rgb[:m].min(1)) / np.maximum(rgb[:m].max(1), 1e-6)
    out[:m] = (fine[:m] == 18) & (lum < 0.38) & ((sat > 0.12) | (lum < 0.30))
    return out


def source_hair_candidate(material_dir: Path, n: int) -> np.ndarray:
    fine = np.load(material_dir / 'gaussian_fine_flame_label.npy').reshape(-1).astype(np.int64)
    material = np.load(material_dir / 'gaussian_material_label.npy').reshape(-1).astype(np.int64)
    out = np.zeros((n,), dtype=bool)
    m = min(n, fine.shape[0], material.shape[0])
    # Fine 18 is FLAME scalp, fine 19 is FLAME hair when present, and
    # material 3 is the appearance-derived hair_like class. This is only a
    # broad source-side candidate pool; precision below decides core/boundary/spill.
    out[:m] = (fine[:m] == 18) | (fine[:m] == 19) | (material[:m] == 3)
    return out


__all__ = ["source_hair_candidate", "source_label_rgb_hair"]
