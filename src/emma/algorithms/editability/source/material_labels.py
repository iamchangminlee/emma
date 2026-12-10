"""Qualified source material-label publication for compute-map."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


FINE_NAMES = [
    "eye_left", "eye_right", "eyelid_left", "eyelid_right", "eye_center",
    "lip_upper_outer", "lip_lower_outer", "lip_inner", "lips_main", "nose",
    "forehead", "ear_left", "ear_right", "ear_center", "neck_upper",
    "neck_lower", "neck_base", "neck", "scalp", "hair", "face_rest", "teeth",
]
MATERIAL_LABEL_MODE = "runtime_flame_fine_plus_teeth_v1"
MATERIAL_NAMES = [
    "skin_face", "skin_neck", "skin_ear", "hair_like", "eye_preserve",
    "mouth_preserve", "teeth_preserve", "cloth_like", "unknown",
]


def build_material_labels(checkpoint: Path, source_path: str, material_dir: Path) -> dict:
    arrays = load_checkpoint_arrays(checkpoint)
    binding = arrays["binding"]
    rgb = arrays["rgb"]
    _verts, faces = load_human_ga_mesh_zero(checkpoint, source_path, None)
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
    save_label_sheet(material_dir / "human_gaussian_material_label_sheet.png", fine, material, rgb)
    save_label_sheet(material_dir / "material_label_row.png", fine, material, rgb)

    material_palette = [
        (189, 140, 120), (160, 120, 100), (205, 125, 95), (55, 42, 35), (80, 80, 150),
        (170, 70, 85), (235, 220, 185), (80, 120, 160), (180, 180, 180),
    ]
    fine_palette = [(int((i * 67) % 255), int((i * 131) % 255), int((i * 191) % 255)) for i in range(len(FINE_NAMES))]
    save_legend(material_dir / "material_label_legend.png", MATERIAL_NAMES, material_palette)
    save_legend(material_dir / "fine_flame_label_legend.png", FINE_NAMES, fine_palette)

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


__all__ = ["FINE_NAMES", "MATERIAL_LABEL_MODE", "MATERIAL_NAMES", "build_material_labels"]
