"""Refine editability using calibrated source and target hair evidence."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from emma.algorithms.editability.routes.build import InitialEditability


def refine_maps(initial: InitialEditability, source_hair_dir: Path, target_hair_dir: Path, output: Path) -> None:
    geometry = initial.target_geometry
    source_volume = initial.source_volume
    preserve_material = initial.preserve_material
    n = geometry.size

    def mask(directory: Path, name: str) -> np.ndarray:
        path = directory / f"gaussian_{name}.npy"
        values = np.load(path, allow_pickle=False)
        if values.shape != (n,):
            raise ValueError(f"{path} must have shape ({n},), got {values.shape}")
        return values

    candidate = mask(source_hair_dir, "source_hair_candidate") > 0.5
    precision = mask(source_hair_dir, "source_hair_precision")
    target_hair = mask(target_hair_dir, "target_hair_mesh_overlap") > 0.5
    target_visible = mask(target_hair_dir, "target_mesh_visible") > 0.5

    # Keep source hair where the target supports it or where the binding is
    # geometrically stable outside the target frontal view.
    core = candidate & (precision >= 0.70)
    boundary = candidate & (precision >= 0.30) & (precision < 0.70)
    keep_hair = core & ((target_visible & target_hair) | (~target_visible & (geometry <= 0.32)))
    hair_to_skin = (core | boundary) & ~keep_hair
    weak_hair = candidate & (precision < 0.30) & (source_volume > 0.2)

    target_geometry = geometry.copy()
    target_geometry[keep_hair] = np.minimum(target_geometry[keep_hair], 0.04)
    target_geometry[preserve_material] = np.minimum(target_geometry[preserve_material], 0.02)

    target_appearance = initial.target_appearance.copy()
    target_appearance[keep_hair] = 0.0
    target_appearance[hair_to_skin] = np.maximum(target_appearance[hair_to_skin], 0.92)
    target_appearance[weak_hair] = np.maximum(target_appearance[weak_hair], 0.72)
    target_appearance[preserve_material] = 0.0

    # Editable regions retain an opacity floor. Only hair and internal mouth
    # materials contribute to hard source preservation.
    coverage = np.zeros_like(source_volume)
    coverage[keep_hair] = 0.98
    coverage[hair_to_skin] = 0.45
    coverage[weak_hair] = 0.42
    editable = target_appearance > 0.5
    coverage[editable] = np.maximum(coverage[editable], 0.35)
    deformed = editable & (geometry > 0.5)
    coverage[deformed] = np.maximum(coverage[deformed], 0.45)
    coverage[preserve_material] = np.maximum(coverage[preserve_material], source_volume[preserve_material])
    source_preservation = np.where(keep_hair | preserve_material, coverage, 0.0)

    uncertainty = initial.uncertainty.copy()
    uncertainty[hair_to_skin] = np.maximum(uncertainty[hair_to_skin], 0.60)
    uncertainty[weak_hair] = np.maximum(uncertainty[weak_hair], 0.62)
    maps = {
        "tgt_geo": target_geometry,
        "tgt_app": target_appearance,
        "src_pres": source_preservation,
        "surf_cover": coverage,
        "uncertain_region": uncertainty,
        "hair": keep_hair,
        "hair2skin": hair_to_skin,
        "subdivision_geometry": geometry,
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, values in maps.items():
        np.save(output / f"gaussian_{name}.npy", values.astype(np.float32))
