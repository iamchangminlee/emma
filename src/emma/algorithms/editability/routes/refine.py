"""Refine editability using calibrated source and target hair evidence."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from emma.algorithms.editability.hair import SourceHair, TargetHair
    from emma.algorithms.editability.routes.build import InitialEditability


def refine_maps(
    initial: InitialEditability, source: SourceHair, target: TargetHair, output: Path,
) -> None:
    initial_geometry = initial.target_geometry
    preservation_coverage = initial.preservation_coverage
    preserve_material = initial.preserve_material
    n = initial_geometry.size

    if any(mask.shape != (n,) or mask.dtype != np.bool_ for mask in (*source, *target)):
        raise ValueError(f"Hair masks must be boolean vectors for {n} Gaussians")

    # Keep reliable hair on the target or on stable faces outside the portrait.
    keep_hair = source.core & (
        (target.visible & target.hair) | (~target.visible & (initial_geometry <= 0.32))
    )
    hair_to_skin = (source.core | source.boundary) & ~keep_hair
    weak_hair = source.weak & (preservation_coverage > 0.2)

    target_geometry = initial_geometry.copy()
    target_geometry[keep_hair] = np.minimum(target_geometry[keep_hair], 0.04)
    target_geometry[preserve_material] = np.minimum(target_geometry[preserve_material], 0.02)

    target_appearance = initial.target_appearance.copy()
    target_appearance[keep_hair] = 0.0
    target_appearance[hair_to_skin] = np.maximum(target_appearance[hair_to_skin], 0.92)
    target_appearance[weak_hair] = np.maximum(target_appearance[weak_hair], 0.72)
    target_appearance[preserve_material] = 0.0

    # Editable regions retain an opacity floor. Only hair and internal mouth
    # materials contribute to hard source preservation.
    coverage = np.zeros_like(preservation_coverage)
    coverage[keep_hair] = 0.98
    coverage[hair_to_skin] = 0.45
    coverage[weak_hair] = 0.42
    editable = target_appearance > 0.5
    coverage[editable] = np.maximum(coverage[editable], 0.35)
    deformed = editable & (initial_geometry > 0.5)
    coverage[deformed] = np.maximum(coverage[deformed], 0.45)
    coverage[preserve_material] = np.maximum(coverage[preserve_material], preservation_coverage[preserve_material])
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
        "hair2skin": hair_to_skin,
        "subdivision_geometry": initial_geometry,
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, values in maps.items():
        np.save(output / f"gaussian_{name}.npy", values.astype(np.float32))
