"""Current scientific source inventory attached to native map manifests."""

from __future__ import annotations

from typing import Any

from emma.paths import EMMS_SOURCE_ROOT
from emma.runtime.integrity import sha256_file


_IMPLEMENTATIONS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("source_avatar_primitives", "map_source_avatar_primitives.py", ("per_face_deviation", "per_face_residual", "classify_material")),
    ("source_checkpoint_decoder", "map_source_checkpoint.py", ("load_checkpoint_arrays",)),
    ("source_flame_semantics", "map_flame_semantics.py", ("canonical_fine_face_labels",)),
    ("source_distribution_prior", "map_distribution_prior.py", ("build_distribution_prior",)),
    ("source_material_labels", "map_material_labels.py", ("build_material_labels",)),
    ("source_material_diagnostics", "map_material_diagnostics.py", ("save_label_sheet", "save_legend")),
    ("source_material_remap", "map_material_remap.py", ("remap_material_labels_from_prune",)),
    ("source_asset_orchestration", "map_source_asset_main.py", ("main",)),
    ("source_hair_masks", "map_source_hair_masks.py", ("source_label_rgb_hair", "source_hair_candidate")),
    ("source_hair_argument_schemas", "map_source_hair_argument_schema_reuse.py", ("install_argument_schemas",)),
    ("source_hair_stage", "map_source_hair_stage.py", ("main",)),
    ("target_hair_stage", "map_target_hair_stage.py", ("main",)),
    ("target_distribution_stage", "map_target_distribution_stage.py", ("main",)),
    ("route_refinement_stage", "map_route_refinement_stage.py", ("main",)),
    ("base_route_stage", "map_base_route_stage.py", ("main",)),
    ("route_render_stage", "map_route_render_stage.py", ("main",)),
    ("mesh_render_stage", "map_mesh_render_stage.py", ("main",)),
    ("mesh_depth_raster", "map_mesh_depth_raster.py", ("rasterize_mesh_depth_cpu",)),
    ("mesh_dependencies", "map_mesh_dependency_reuse.py", ("install_mesh_dependencies",)),
    ("canonical_multiview_assembly", "map_multiview_reuse.py", ("build_ga_scene_multiview_items",)),
    ("canonical_multiview_dependencies", "map_multiview_dependency_reuse.py", ("install_multiview_dependencies",)),
    ("target_hair_model_loader", "map_target_hair_model_loader_reuse.py", ("install_model_loader",)),
    ("route_render_model_loader", "map_target_hair_model_loader_reuse.py", ("install_model_loader",)),
    ("source_hair_target_helpers", "map_source_hair_target_helper_reuse.py", ("install_target_helpers",)),
    ("source_hair_checkpoint_loader", "map_source_hair_checkpoint_reuse.py", ("install_checkpoint_loader",)),
    ("source_hair_render_primitives", "map_source_hair_render_primitives.py", ("project_gaussian_centers_to_pixels", "render_current_bound_mesh_alpha")),
    ("source_hair_gaussian_renderer", "map_source_hair_gaussian_render_reuse.py", ("install_gaussian_render",)),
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
