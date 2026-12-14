"""Inputs, stage outputs and checkpoint verification for morphing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from emma.optimization.settings import PAPER_SETTINGS, PaperSettings
from emma.pipeline.inputs import EditPlan, Supervision, verify_artifact, verify_prepared_inputs
from emma.runtime.integrity import verified_document, sha256_file


class OptimizationContextError(RuntimeError):
    """Invalid inputs or missing checkpoints for morphing."""


@dataclass(frozen=True)
class OptimizationInputs:
    checkpoint: Path
    source_scene: Path
    target_front: Path
    target_param: Path
    target_obj: Path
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
    warmup_checkpoint: Path
    selector_dir: Path
    selector_parents: Path
    mean_radius: Path
    birth_dir: Path
    birth_checkpoint: Path
    birth_parent_lineage: Path
    joint_checkpoint: Path
    sh0_checkpoint: Path
    hair_appearance_checkpoint: Path
    hair_surface_checkpoint: Path
    final_checkpoint: Path
    controls_dir: Path
    preblend_checkpoint: Path
    scale_dir: Path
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
        hair_dir = root / "hair"
        appearance_model = hair_dir / "appearance"
        surface_model = hair_dir / "surface"
        final = root / "refinement" / "avatar.pth"
        if (root / "optimization_manifest.json").is_file() and not final.exists():
            # Completed runs from the original release use a longer checkpoint path.
            case = plan.case
            tag = (f"headonly_custom_{case.style_slug}_s1_"
                   "variable_child_capacity_v11_full_fast_hair2skin_first_surface_a20b20")
            final = root / "analysis" / tag / case.style / "checkpoints" / f"chkpnt_{tag}_joint_e20.pth"

        def checkpoint(directory: Path, iteration: int) -> Path:
            return directory / "checkpoints" / f"chkpnt_mv_anim_gs_conf_{iteration:06d}.pth"

        return cls(
            root=root,
            warmup_checkpoint=checkpoint(warmup_model, recipe.warmup_iterations),
            selector_dir=selector_dir,
            selector_parents=selector_dir / "selected_parent_indices.npy",
            mean_radius=selector_dir / "mean_radius.npy",
            birth_dir=birth_dir,
            birth_checkpoint=birth_dir / "checkpoints/avatar.pth",
            joint_checkpoint=checkpoint(joint_model, recipe.joint_iterations),
            birth_parent_lineage=birth_dir / "parent_lineage.npy",
            sh0_checkpoint=root / "appearance" / "avatar.pth",
            hair_appearance_checkpoint=checkpoint(appearance_model, recipe.hair_to_skin.appearance_iterations),
            hair_surface_checkpoint=checkpoint(surface_model, recipe.hair_to_skin.surface_iterations),
            final_checkpoint=final,
            controls_dir=root / "controls",
            preblend_checkpoint=root / "initialization/avatar.pth",
            scale_dir=root / "coverage",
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


def optimization_context(plan: EditPlan, target: Supervision, map_manifest: dict) -> OptimizationContext:
    recipe = PAPER_SETTINGS
    if (map_manifest.get("preprocess_manifest") != str(plan.preprocess_manifest)
            or map_manifest.get("preprocess_manifest_sha256") != sha256_file(plan.preprocess_manifest)):
        raise OptimizationContextError("editability maps were prepared for different target supervision")
    map_paths = map_manifest["paths"]
    route_dir = Path(map_paths["route"])
    source = plan.inputs
    inputs = OptimizationInputs(
        checkpoint=source.source_checkpoint,
        source_scene=source.source_scene,
        target_front=target.front,
        target_param=target.flame,
        target_obj=target.mesh,
        front_camera=source.training_camera,
        neutral_motion=target.neutral_motion,
        side_motion=target.side_motion,
        route_dir=route_dir,
        subdivision_geometry=route_dir / "gaussian_subdivision_geometry.npy",
        distribution_prior_dir=Path(map_paths["distribution_dir"]),
        front_reliable_protect_mask=target.protect_mask,
        map_manifest=plan.map_root / "map_manifest.json",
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


def verify_final_checkpoint(plan: EditPlan, paths: OptimizationPaths, *, fitting_fingerprint=None) -> dict:
    """Verify a completed checkpoint before using it for export or fitting reuse."""
    document = verified_document(paths.final_manifest, "manifest_payload_sha256")
    checkpoint = paths.final_checkpoint
    final = document.get("artifacts", {}).get("final_checkpoint", {})
    if (document.get("status") != "completed" or document.get("run_id") != plan.run_id
            or document.get("case_key") != plan.case.key
            or final.get("path") != str(checkpoint) or checkpoint.resolve() != checkpoint
            or not checkpoint.is_file() or final.get("sha256") != sha256_file(checkpoint)):
        raise OptimizationContextError(f"completed checkpoint does not match {paths.final_manifest}")
    if fitting_fingerprint is not None and (
        document.get("fitting_fingerprint") != fitting_fingerprint
        or document.get("map_manifest_sha256") != sha256_file(plan.map_root / "map_manifest.json")
    ):
        raise OptimizationContextError(
            "This run used different code or settings. Use a fresh --run-id or --reexport."
        )
    return document


def export_identity(plan: EditPlan, document: dict) -> Path:
    """Authenticate the fitted identity without requiring intermediate renders or maps."""
    from emma.preprocessing.context import TargetPreprocessPaths

    paths = TargetPreprocessPaths.build(plan)
    if "input_manifest_sha256" in document:
        if (document["input_manifest_sha256"] != plan.input_bundle.manifest_sha256
                or document.get("supervision_id") != plan.supervision_id or document.get("map_id") != plan.map_id):
            raise OptimizationContextError("checkpoint belongs to different inputs")
        record = document["artifacts"]["fitted_identity"]
        expected = paths.final_param
    else:
        # Earlier exports bind the identity indirectly through the two linked manifests.
        path = plan.map_root / "map_manifest.json"
        maps = verified_document(path, "manifest_payload_sha256")
        if (path.resolve() != path or maps.get("run_id") != plan.map_id
                or maps.get("kind") != "emms.native-headonly-map" or maps.get("status") != "completed"
                or maps.get("recipe_id", plan.recipe_id) != plan.recipe_id
                or maps.get("schema_version") not in (1, 2, 3, 4, 5)
                or ("map_manifest_sha256" in document and document["map_manifest_sha256"] != sha256_file(path))
                or maps.get("preprocess_manifest") != str(plan.preprocess_manifest)
                or maps.get("preprocess_manifest_sha256") != sha256_file(plan.preprocess_manifest)):
            raise OptimizationContextError("saved checkpoint and supervision disagree")
        target = verify_prepared_inputs(plan)
        expected = paths.front_refit / "ga_front_refit_shape_static.npz"
        key = f"handoff/{plan.case.key}/{expected.name}"
        record, = (r for r in target["generated_records"] if r["logical_path"] == key)
        if record["artifact_type"] != "regular_file":
            raise OptimizationContextError("invalid fitted identity")
    identity = verify_artifact(record, paths.root)
    if identity != expected:
        raise OptimizationContextError(f"unexpected fitted identity: {identity}")
    return identity
