"""Qualified material-label remapping for pruned source checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from emma.algorithms.editability.source.material_labels import (
    FINE_NAMES,
    MATERIAL_LABEL_MODE,
    MATERIAL_NAMES,
)


def remap_material_labels_from_prune(
    source_material_dir: Path,
    prune_mask_path: Path,
    checkpoint: Path,
    source_path: str,
    material_dir: Path,
) -> dict:
    """Build material labels for a pruned checkpoint by preserving original Gaussian order.

    Cloth pruning removes arbitrary Gaussian rows from the source checkpoint.  The
    material/fine-label assets are per-Gaussian arrays, so recomputing them from
    a simplified mesh label helper can silently misalign labels.  When the
    original full-label assets and the prune mask are available, the correct
    operation is exactly the same row selection used by prune_checkpoint:
    kept_labels = full_labels[~prune_mask].
    """
    arrays = load_checkpoint_arrays(checkpoint)
    target_n = int(arrays["binding"].shape[0])
    prune_mask = np.load(prune_mask_path).reshape(-1).astype(bool)
    keep = ~prune_mask
    if int(keep.sum()) != target_n:
        raise RuntimeError(
            f"Prune mask keep count {int(keep.sum())} does not match checkpoint Gaussian count {target_n}"
        )

    required = [
        "gaussian_fine_flame_label.npy",
        "gaussian_material_label.npy",
        "gaussian_material_confidence.npy",
        "gaussian_dc_rgb.npy",
    ]
    for name in required:
        src = source_material_dir / name
        if not src.exists():
            raise FileNotFoundError(src)
        arr = np.load(src)
        if arr.shape[0] != prune_mask.shape[0]:
            raise RuntimeError(f"{src} N={arr.shape[0]} does not match prune mask N={prune_mask.shape[0]}")

    fine = np.load(source_material_dir / "gaussian_fine_flame_label.npy").reshape(-1).astype(np.int64)[keep]
    material = np.load(source_material_dir / "gaussian_material_label.npy").reshape(-1).astype(np.int64)[keep]
    confidence = np.load(source_material_dir / "gaussian_material_confidence.npy").reshape(-1).astype(np.float32)[keep]
    rgb = np.load(source_material_dir / "gaussian_dc_rgb.npy").reshape(-1, 3).astype(np.float32)[keep]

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
        "source_material_dir": str(source_material_dir),
        "prune_mask": str(prune_mask_path),
        "num_gaussians": int(target_n),
        "full_num_gaussians": int(prune_mask.shape[0]),
        "pruned_count": int(prune_mask.sum()),
        "kept_count": int(keep.sum()),
        "label_mode": MATERIAL_LABEL_MODE,
        "fine_names": FINE_NAMES,
        "material_names": MATERIAL_NAMES,
        "material_counts": {MATERIAL_NAMES[i]: int((material == i).sum()) for i in range(len(MATERIAL_NAMES))},
        "mode": "remapped_from_full_labels_with_prune_mask",
    }
    (material_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


__all__ = ["remap_material_labels_from_prune"]
