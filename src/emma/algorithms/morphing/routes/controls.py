"""Derive optimizer weights and the initial face-local destination for each Gaussian."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from emma.algorithms.morphing.routes.materialize import load_scalar_map


CONTROL_FILENAMES = {
    "geo_edit": "gaussian_geo_edit.npy",
    "app_edit": "gaussian_app_edit.npy",
    "opacity_edit": "gaussian_opacity_edit.npy",
    "source_alpha_preserve": "gaussian_source_alpha_preserve.npy",
}


def build_route_controls(route_dir: Path, count: int, output_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Compute fitting weights and return the two used for the initial transport."""
    def mask(name):
        return load_scalar_map(route_dir / f"gaussian_{name}.npy", count).clip(0, 1)

    target_geo = mask("tgt_geo")
    target_app = mask("tgt_app")
    preservation = mask("src_pres")
    surface_cover = mask("surf_cover")
    hair_to_skin = mask("hair2skin")
    uncertainty = mask("uncertain_region")

    source_block = np.clip((preservation - 0.15) / (1.0 - 0.15), 0.0, 1.0)
    source_release = 1.0 - 0.98 * source_block
    uncertainty_release = 1.0 - 0.35 * uncertainty
    geometry = np.clip(np.maximum(target_geo, hair_to_skin) * source_release * uncertainty_release, 0.0, 1.0)
    appearance = np.clip(np.maximum(target_app, hair_to_skin) * source_release * uncertainty_release, 0.0, 1.0)
    opacity = np.clip(np.maximum(hair_to_skin, target_geo) * source_release, 0.0, 1.0)
    source_alpha = surface_cover * (1.0 - opacity)
    source_alpha = np.clip(source_alpha * (1.0 - hair_to_skin), 0.0, 1.0)

    output_dir.mkdir(parents=True, exist_ok=False)
    arrays = {
        "geo_edit": geometry,
        "app_edit": appearance,
        "opacity_edit": opacity,
        "source_alpha_preserve": source_alpha,
    }
    for name, values in arrays.items():
        np.save(output_dir / CONTROL_FILENAMES[name], values.astype(np.float32), allow_pickle=False)
    return geometry, preservation
