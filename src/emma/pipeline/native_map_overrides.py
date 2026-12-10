"""Current scientific source inventory attached to native map manifests."""

from __future__ import annotations

from typing import Any

from emma.paths import EMMS_SOURCE_ROOT
from emma.runtime.integrity import sha256_file


_IMPLEMENTATIONS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("source_avatar_primitives", "editability/source/avatar_geometry.py", ("per_face_deviation", "per_face_residual", "classify_material")),
    ("source_checkpoint_decoder", "editability/source/checkpoint.py", ("load_checkpoint_arrays",)),
    ("source_flame_semantics", "editability/source/flame_semantics.py", ("canonical_fine_face_labels",)),
    ("source_distribution_prior", "editability/source/distribution_prior.py", ("build_distribution_prior",)),
    ("source_material_labels", "editability/source/material_labels.py", ("build_material_labels",)),
    ("source_material_diagnostics", "editability/source/material_diagnostics.py", ("save_label_sheet", "save_legend")),
    ("source_material_remap", "editability/source/material_remap.py", ("remap_material_labels_from_prune",)),
    ("source_asset_orchestration", "editability/source/assets.py", ("main",)),
    ("source_hair_masks", "editability/source/hair_masks.py", ("source_label_rgb_hair", "source_hair_candidate")),
    ("source_hair_argument_schemas", "editability/adapters/argument_schemas.py", ("install_argument_schemas",)),
    ("source_hair_stage", "editability/source/hair.py", ("main",)),
    ("target_hair_stage", "editability/target/hair.py", ("main",)),
    ("target_distribution_stage", "editability/target/distribution.py", ("main",)),
    ("route_refinement_stage", "editability/routes/refine.py", ("main",)),
    ("base_route_stage", "editability/routes/build.py", ("main",)),
    ("route_render_stage", "editability/routes/render.py", ("main",)),
    ("mesh_render_stage", "editability/target/mesh_render.py", ("main",)),
    ("mesh_depth_raster", "editability/target/mesh_depth.py", ("rasterize_mesh_depth_cpu",)),
    ("mesh_dependencies", "editability/adapters/mesh_dependencies.py", ("install_mesh_dependencies",)),
    ("canonical_multiview_assembly", "editability/adapters/multiview.py", ("build_ga_scene_multiview_items",)),
    ("canonical_multiview_dependencies", "editability/adapters/multiview_dependencies.py", ("install_multiview_dependencies",)),
    ("target_hair_model_loader", "editability/adapters/model_loader.py", ("install_model_loader",)),
    ("route_render_model_loader", "editability/adapters/model_loader.py", ("install_model_loader",)),
    ("source_hair_target_helpers", "editability/adapters/target_helpers.py", ("install_target_helpers",)),
    ("source_hair_checkpoint_loader", "editability/adapters/checkpoint_loader.py", ("install_checkpoint_loader",)),
    ("source_hair_render_primitives", "editability/source/hair_render.py", ("project_gaussian_centers_to_pixels", "render_current_bound_mesh_alpha")),
    ("source_hair_gaussian_renderer", "editability/adapters/gaussian_renderer.py", ("install_gaussian_render",)),
)


def native_map_override_records() -> dict[str, dict[str, Any]]:
    """Hash the exact active implementation files in stable stage order."""

    root = EMMS_SOURCE_ROOT / "src" / "emma" / "algorithms"
    records: dict[str, dict[str, Any]] = {}
    for identifier, filename, symbols in _IMPLEMENTATIONS:
        path = root / filename
        records[identifier] = {
            "status": "active-source-bound",
            "production_binding_symbols": list(symbols),
            "implementation": {
                "path": str(path),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            },
        }
    return records


__all__ = ["native_map_override_records"]
