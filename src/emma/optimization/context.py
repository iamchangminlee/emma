"""Typed paths and verified inputs for one native paper optimization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from emma.optimization.settings import PAPER_SETTINGS, PaperSettings
from emma.pipeline.inputs import EditPlan, plan_edit, prepared_record_paths
from emma.runtime.integrity import verified_document, sha256_file


class OptimizationContextError(RuntimeError):
    """Raised when a native optimization input or path contract is invalid."""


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
    subdivision_geometry: Path
    distribution_prior_dir: Path
    front_reliable_protect_mask: Path
    map_manifest: Path


@dataclass(frozen=True)
class OptimizationPaths:
    root: Path
    warmup_model: Path
    warmup_checkpoint: Path
    selector_dir: Path
    selector_parents: Path
    mean_radius: Path
    birth_dir: Path
    birth_checkpoint: Path
    birth_child_counts: Path
    birth_parent_lineage: Path
    birth_lineage_slot: Path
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
    final_checkpoint: Path
    controls_dir: Path
    preblend_checkpoint: Path
    scale_dir: Path
    warmup_routes: Path
    joint_routes: Path
    stage_receipts: Path
    logs: Path
    final_manifest: Path

    @classmethod
    def build(cls, plan: EditPlan, recipe: PaperSettings) -> "OptimizationPaths":
        root = plan.optimization_root
        warmup_model = root / "warmup"
        selector_dir = root / "parents"
        birth_dir = root / "subdivision"
        joint_model = root / "joint"
        sh0_dir = root / "appearance"
        hair_dir = root / "hair"
        appearance_model = hair_dir / "appearance"
        surface_model = hair_dir / "surface"
        first_dir = root / "refinement"
        final = first_dir / "avatar.pth"
        if (root / "optimization_manifest.json").is_file() and not final.exists():
            # Completed runs from the original release use a longer checkpoint path.
            case = plan.case
            tag = (f"headonly_{case.identity}_{case.style_slug}_s{case.variant}_"
                   f"variable_child_capacity_v11_{recipe.ablation}_fast_hair2skin_first_surface_a20b20")
            final = root / "analysis" / tag / case.style / "checkpoints" / f"chkpnt_{tag}_joint_e20.pth"

        def checkpoint(directory: Path, iteration: int) -> Path:
            return directory / "checkpoints" / f"chkpnt_mv_anim_gs_conf_{iteration:06d}.pth"

        return cls(
            root=root,
            warmup_model=warmup_model,
            warmup_checkpoint=checkpoint(warmup_model, recipe.warmup_iterations),
            selector_dir=selector_dir,
            selector_parents=selector_dir / "selected_parent_indices.npy",
            mean_radius=selector_dir / "mean_radius.npy",
            birth_dir=birth_dir,
            birth_checkpoint=birth_dir / "checkpoints/avatar.pth",
            joint_model=joint_model,
            joint_checkpoint=checkpoint(joint_model, recipe.joint_iterations),
            birth_child_counts=birth_dir / "child_counts_per_parent.npy",
            birth_parent_lineage=birth_dir / "parent_lineage.npy",
            birth_lineage_slot=birth_dir / "lineage_slot.npy",
            sh0_dir=sh0_dir,
            sh0_checkpoint=sh0_dir / "avatar.pth",
            hair_dir=hair_dir,
            hair_summary=hair_dir / "summary.json",
            hair_family_mask=hair_dir / "hair2skin_family_mask.npy",
            hair_appearance_routes=hair_dir / "appearance_routes",
            hair_surface_routes=hair_dir / "surface_routes",
            hair_appearance_model=appearance_model,
            hair_surface_model=surface_model,
            hair_normal_checkpoint=hair_dir / "normal_snap_checkpoint.pth",
            hair_normal_summary=hair_dir / "normal_snap_summary.json",
            hair_appearance_checkpoint=checkpoint(appearance_model, recipe.hair_to_skin.appearance_iterations),
            hair_surface_checkpoint=checkpoint(surface_model, recipe.hair_to_skin.surface_iterations),
            first_surface_dir=first_dir,
            final_checkpoint=final,
            controls_dir=root / "controls",
            preblend_checkpoint=root / "initialization/avatar.pth",
            scale_dir=root / "coverage",
            warmup_routes=root / "maps/source",
            joint_routes=root / "maps/subdivided",
            stage_receipts=root / "_stage_receipts",
            logs=root / "_logs",
            final_manifest=root / "optimization_manifest.json",
        )


@dataclass(frozen=True)
class OptimizationContext:
    plan: EditPlan
    recipe: PaperSettings
    inputs: OptimizationInputs
    paths: OptimizationPaths


def load_optimization_context(*, case_key: str, run_id: str) -> OptimizationContext:
    plan = plan_edit(case_key=case_key, run_id=run_id)
    return optimization_context(plan, prepared_record_paths(plan))


def optimization_context(plan: EditPlan, records: dict[str, Path]) -> OptimizationContext:
    recipe = PAPER_SETTINGS
    map_manifest_path = plan.map_root / "map_manifest.json"
    try:
        from emma.pipeline.editability import MapError, verify_map_manifest

        map_manifest = verify_map_manifest(
            map_manifest_path,
            run_id=plan.run_id,
            recipe_id=recipe.recipe_id,
        )
    except MapError as error:
        raise OptimizationContextError(str(error)) from error
    if (map_manifest.get("preprocess_manifest") != str(plan.preprocess_manifest)
            or map_manifest.get("preprocess_manifest_sha256") != sha256_file(plan.preprocess_manifest)):
        raise OptimizationContextError("editability maps were prepared for different target supervision")
    map_paths = map_manifest["paths"]
    route_dir = Path(map_paths["route"])
    if "route_distribution" in map_paths:
        # Completed maps from older releases stored the initial geometry separately.
        subdivision_geometry = Path(map_paths["route_distribution"]) / "gaussian_mesh_geometry.npy"
    else:
        subdivision_geometry = route_dir / "gaussian_subdivision_geometry.npy"
    case = plan.case
    prefix = f"{case.identity}/{case.style}/{case.variant}"
    source_scene = records[f"sources/{case.identity}/scene"]
    protect_mask_key = f"handoff/{prefix}/front_reliable_protect_mask.png"
    front_reliable_protect_mask = records[protect_mask_key]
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
        route_dir=route_dir,
        subdivision_geometry=subdivision_geometry,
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


def verify_final_checkpoint(context: OptimizationContext, *, fitting_fingerprint: str | None = None) -> None:
    """Check the final checkpoint before exporting or resuming a completed run."""
    path = context.paths.final_manifest
    document = verified_document(path, "manifest_payload_sha256")
    final = document.get("artifacts", {}).get("final_checkpoint", {})
    checkpoint = context.paths.final_checkpoint
    if (
        document.get("status") != "completed"
        or document.get("run_id") != context.plan.run_id
        or document.get("case_key") != context.plan.case.legacy_case_key
        or final.get("path") != str(checkpoint)
        or checkpoint.is_symlink()
        or final.get("sha256") != sha256_file(checkpoint)
    ):
        raise OptimizationContextError(f"completed checkpoint does not match {path}")
    if fitting_fingerprint is not None and document.get("fitting_fingerprint") != fitting_fingerprint:
        raise OptimizationContextError(
            "this run was completed with different or unrecorded fitting code or settings. "
            "Use a fresh --run-id to fit again, or --reexport to export the saved checkpoint."
        )


__all__ = [
    "OptimizationContext",
    "OptimizationContextError",
    "OptimizationInputs",
    "OptimizationPaths",
    "load_optimization_context",
]
