"""Typed paths and verified inputs for one native Full V11 optimization."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from emma.inputs.optimization_supplement import (
    OptimizationSupplementError,
    load_optimizer_supplement,
)
from emma.optimization.paper_recipe import FULL_V11_RECIPE, FullV11Recipe
from emma.pipeline.candidate_case import CandidateCasePlan, plan_candidate_case
from emma.runtime.profile import fingerprint


class OptimizationContextError(RuntimeError):
    """Raised when a native optimization input or path contract is invalid."""


def _verified_json(path: Path, payload_key: str) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise OptimizationContextError(f"missing or unsafe manifest: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    claimed = document.pop(payload_key, None)
    if claimed != fingerprint(document):
        raise OptimizationContextError(f"manifest fingerprint mismatch: {path}")
    document[payload_key] = claimed
    return document


@dataclass(frozen=True)
class OptimizationInputs:
    checkpoint: Path
    source_scene: Path
    flame_motion_source: Path
    target_front: Path
    target_param: Path
    target_obj: Path
    target_template: Path
    front_camera: Path
    neutral_motion: Path
    side_motion: Path
    route_dir: Path
    route_distribution_dir: Path
    material_dir: Path
    distribution_prior_dir: Path
    front_reliable_protect_mask: Path
    map_manifest: Path


@dataclass(frozen=True)
class OptimizationPaths:
    root: Path
    pipeline_tag: str
    coverage_dir: Path
    coverage_checkpoint: Path
    coverage_summary: Path
    warmup_model: Path
    warmup_checkpoint: Path
    warmup_receipt: Path
    selector_dir: Path
    selector_summary: Path
    selector_parents: Path
    selector_metrics: Path
    selector_checkpoint: Path
    birth_dir: Path
    birth_checkpoint: Path
    birth_summary: Path
    birth_parents: Path
    birth_metrics: Path
    birth_route_parents: Path
    birth_route_slots: Path
    birth_child_counts: Path
    birth_family_offsets: Path
    birth_family_indices: Path
    birth_parent_lineage: Path
    birth_root_lineage: Path
    birth_lineage_slot: Path
    birth_topology_manifest: Path
    joint_model: Path
    joint_checkpoint: Path
    sh0_dir: Path
    sh0_checkpoint: Path
    hair_dir: Path
    hair_summary: Path
    hair_family_mask: Path
    hair_appearance_routes: Path
    hair_surface_routes: Path
    hair_appearance_model: Path
    hair_surface_model: Path
    hair_normal_checkpoint: Path
    hair_normal_summary: Path
    hair_appearance_checkpoint: Path
    hair_surface_checkpoint: Path
    first_surface_dir: Path
    first_surface_summary: Path
    first_surface_history: Path
    first_surface_selection: Path
    first_surface_color_checkpoint: Path
    final_checkpoint: Path
    controls_dir: Path
    preblend_dir: Path
    preblend_checkpoint: Path
    scale_dir: Path
    provenance_dir: Path
    topology_dir: Path
    warmup_routes: Path
    joint_routes: Path
    stage_receipts: Path
    joint_route_manifest: Path
    joint_route_environment: Path
    logs: Path
    compatibility_map_env: Path
    final_manifest: Path

    @classmethod
    def build(cls, plan: CandidateCasePlan, recipe: FullV11Recipe) -> "OptimizationPaths":
        case = plan.case
        tag = (
            f"headonly_{case.identity}_{case.style_slug}_s{case.variant}_"
            f"variable_child_capacity_v11_{recipe.ablation}_fast"
        )
        root = plan.optimization_root
        analysis = root / "analysis"
        intermediate = root / "intermediate"
        provenance = root / "provenance"
        coverage_tag = f"{tag}_coverage"
        warmup_tag = f"{tag}_warmup"
        selector_tag = f"{tag}_variable_child_capacity_v11_selection"
        birth_tag = f"{tag}_variable_child_capacity_v11_birth"
        joint_tag = f"{tag}_joint"
        sh0_tag = f"{tag}_sh0"
        hair_tag = f"{tag}_hair2skin_surface"
        first_tag = f"{tag}_hair2skin_first_surface_a20b20"
        coverage_dir = analysis / coverage_tag / case.style
        warmup_model = root / "optim" / (
            f"ghost_{case.style}_routecore_i{recipe.warmup_iterations}_{warmup_tag}"
        )
        selector_dir = analysis / selector_tag / case.style
        birth_dir = analysis / birth_tag / case.style
        joint_model = root / "optim" / (
            f"ghost_{case.style}_routecore_i{recipe.joint_iterations}_{joint_tag}"
        )
        sh0_dir = analysis / sh0_tag / case.style
        hair_dir = analysis / hair_tag / case.style
        appearance_model = root / "optim" / (
            f"ghost_{case.style}_routecore_i150_{hair_tag}_appearance"
        )
        surface_model = root / "optim" / (
            f"ghost_{case.style}_routecore_i150_{hair_tag}_surface"
        )
        first_dir = analysis / first_tag / case.style
        preblend_percent = int(round(recipe.preblend * 100.0))
        return cls(
            root=root,
            pipeline_tag=tag,
            coverage_dir=coverage_dir,
            coverage_checkpoint=coverage_dir / "checkpoints" / f"chkpnt_{coverage_tag}_e012.pth",
            coverage_summary=coverage_dir / "summary.json",
            warmup_model=warmup_model,
            warmup_checkpoint=warmup_model / "checkpoints" / "chkpnt_mv_anim_gs_conf_000200.pth",
            selector_dir=selector_dir,
            selector_summary=selector_dir / "summary.json",
            warmup_receipt=(
                root
                / "_stage_receipts"
                / (
                    "warmup.json"
                    if recipe.adaptive_subdivision_enabled
                    else "paired-full-warmup.json"
                )
            ),
            selector_parents=selector_dir / "selected_parent_indices.npy",
            selector_metrics=selector_dir / "contributor_metrics.npz",
            birth_dir=birth_dir,
            birth_checkpoint=birth_dir / "checkpoints" / f"chkpnt_{birth_tag}_e000.pth",
            selector_checkpoint=selector_dir / "checkpoints" / f"chkpnt_{selector_tag}_e000.pth",
            joint_model=joint_model,
            joint_checkpoint=joint_model / "checkpoints" / "chkpnt_mv_anim_gs_conf_000300.pth",
            birth_summary=birth_dir / "summary.json",
            birth_parents=birth_dir / "selected_parent_indices.npy",
            birth_metrics=birth_dir / "allocation_metrics.npz",
            birth_route_parents=birth_dir / "route_parent_indices.npy",
            birth_route_slots=birth_dir / "route_lineage_slot.npy",
            birth_child_counts=birth_dir / "child_counts_per_parent.npy",
            birth_family_offsets=birth_dir / "family_offsets.npy",
            birth_family_indices=birth_dir / "family_indices.npy",
            birth_parent_lineage=birth_dir / "parent_lineage.npy",
            birth_root_lineage=birth_dir / "root_lineage.npy",
            birth_lineage_slot=birth_dir / "lineage_slot.npy",
            birth_topology_manifest=birth_dir / "topology_manifest.json",
            sh0_dir=sh0_dir,
            sh0_checkpoint=sh0_dir / "checkpoints" / f"chkpnt_{sh0_tag}_e010.pth",
            hair_dir=hair_dir,
            hair_summary=hair_dir / "summary.json",
            hair_family_mask=hair_dir / "hair2skin_family_mask.npy",
            hair_appearance_routes=hair_dir / "appearance_routes",
            hair_surface_routes=hair_dir / "surface_routes",
            hair_appearance_model=appearance_model,
            hair_surface_model=surface_model,
            hair_normal_checkpoint=hair_dir / "normal_snap_checkpoint.pth",
            hair_normal_summary=hair_dir / "normal_snap_summary.json",
            hair_appearance_checkpoint=appearance_model / "checkpoints" / "chkpnt_mv_anim_gs_conf_000150.pth",
            hair_surface_checkpoint=surface_model / "checkpoints" / "chkpnt_mv_anim_gs_conf_000150.pth",
            first_surface_dir=first_dir,
            first_surface_summary=first_dir / "summary.json",
            first_surface_history=first_dir / "history.json",
            first_surface_selection=first_dir / "selection_arrays.npz",
            first_surface_color_checkpoint=first_dir / "checkpoints" / f"chkpnt_{first_tag}_color_e20.pth",
            final_checkpoint=first_dir / "checkpoints" / f"chkpnt_{first_tag}_joint_e20.pth",
            controls_dir=intermediate / "optimizer_route_controls_clean_v1",
            preblend_dir=intermediate / "routecore_pretransport_v1",
            preblend_checkpoint=(
                intermediate
                / "routecore_pretransport_v1"
                / f"blend_{preblend_percent:03d}.pth"
            ),
            scale_dir=intermediate / "scale_routes_coverage_v1",
            provenance_dir=provenance,
            topology_dir=provenance / "route_topology",
            warmup_routes=provenance / "route_overrides" / "source_identity",
            joint_routes=provenance / "route_overrides" / "variable_children_v11",
            stage_receipts=root / "_stage_receipts",
            logs=root / "_logs",
            compatibility_map_env=root / "_compatibility" / "map_outputs.env",
            joint_route_manifest=(
                provenance / "route_overrides" / "variable_children_v11"
                / "route_lineage_manifest.json"
            ),
            joint_route_environment=(
                provenance / "route_overrides" / "variable_children_v11"
                / "route_outputs.env"
            ),
            final_manifest=root / "optimization_manifest.json",
        )


@dataclass(frozen=True)
class OptimizationContext:
    plan: CandidateCasePlan
    recipe: FullV11Recipe
    inputs: OptimizationInputs
    paths: OptimizationPaths


def _records(plan: CandidateCasePlan) -> dict[str, Path]:
    from emma.pipeline.candidate_case import (
        CandidateCaseError,
        prepared_record_paths,
    )

    try:
        return prepared_record_paths(plan)
    except CandidateCaseError as error:
        raise OptimizationContextError(str(error)) from error


def load_optimization_context(
    *, case_key: str, run_id: str, recipe: FullV11Recipe = FULL_V11_RECIPE
) -> OptimizationContext:
    plan = plan_candidate_case(
        case_key=case_key, run_id=run_id, recipe_id=recipe.recipe_id
    )
    preprocess = _verified_json(plan.preprocess_manifest, "manifest_payload_sha256")
    if preprocess.get("status") != "completed":
        raise OptimizationContextError("preprocess handoff is incomplete")
    if preprocess.get("recipe_id", "emms_gpt_full_v11") != recipe.recipe_id:
        raise OptimizationContextError("preprocess handoff recipe mismatch")
    map_manifest_path = plan.map_root / "map_manifest.json"
    try:
        from emma.pipeline.native_map import NativeMapError, verify_native_map_manifest

        map_manifest = verify_native_map_manifest(
            map_manifest_path,
            run_id=run_id,
            recipe_id=recipe.recipe_id,
        )
    except NativeMapError as error:
        raise OptimizationContextError(str(error)) from error
    records = _records(plan)
    case = plan.case
    prefix = f"{case.identity}/{case.style}/{case.variant}"
    source_scene = records[f"sources/{case.identity}/scene"]
    protect_mask_key = f"handoff/{prefix}/front_reliable_protect_mask.png"
    front_reliable_protect_mask = records.get(protect_mask_key)
    if front_reliable_protect_mask is None:
        try:
            front_reliable_protect_mask = load_optimizer_supplement(
                case_key=case_key, name="front_reliable_protect_mask.png"
            )
        except OptimizationSupplementError as error:
            raise OptimizationContextError(str(error)) from error
    inputs = OptimizationInputs(
        checkpoint=records[f"sources/{case.identity}/chkpnt600000.pth"],
        source_scene=source_scene,
        flame_motion_source=source_scene / "flame_param",
        target_front=records[f"handoff/{prefix}/front_lmk_aligned_to_ga_mesh.png"],
        target_param=records[f"handoff/{prefix}/ga_front_refit_shape_static.npz"],
        target_obj=records[f"handoff/{prefix}/consensus_texture_mesh.obj"],
        target_template=records[f"map_prerequisites/{prefix}/target_template.obj"],
        front_camera=records[f"cameras/training/{case.identity}.json"],
        neutral_motion=records[f"map_prerequisites/{prefix}/source_neutral_motion.npz"],
        side_motion=records[f"map_prerequisites/{prefix}/source_side_motion.npz"],
        route_dir=Path(map_manifest["paths"]["route"]),
        route_distribution_dir=Path(map_manifest["paths"]["route_distribution"]),
        material_dir=Path(map_manifest["paths"]["material_dir"]),
        distribution_prior_dir=Path(map_manifest["paths"]["distribution_dir"]),
        front_reliable_protect_mask=front_reliable_protect_mask,
        map_manifest=map_manifest_path,
    )
    for value in inputs.__dict__.values():
        if isinstance(value, Path) and not value.exists():
            raise OptimizationContextError(f"optimization input is missing: {value}")
    return OptimizationContext(
        plan=plan,
        recipe=recipe,
        inputs=inputs,
        paths=OptimizationPaths.build(plan, recipe),
    )


__all__ = [
    "OptimizationContext",
    "OptimizationContextError",
    "OptimizationInputs",
    "OptimizationPaths",
    "load_optimization_context",
]
