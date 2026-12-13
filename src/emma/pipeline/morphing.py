"""Apply editability maps, subdivide the avatar, and refine its visible surface."""

from __future__ import annotations

import json
import os
from pathlib import Path

from emma.algorithms.morphing.routes import controls, materialize
from emma.algorithms.morphing.optimizer import artifacts, schedule
from emma.optimization.context import optimization_context, verify_final_checkpoint
from emma.optimization.process import (
    PYTHON, build_environment, publish_stage_receipt, GA_ROOT,
    sha256, stage_is_current,
)
from emma.paths import EMMS_SOURCE_ROOT
from emma.pipeline.inputs import EditPlan, Supervision
from emma.runtime.dependency_lock import LOCK_PATH
from emma.runtime.seeded_python import run_worker
from emma.runtime.integrity import fingerprint, write_exclusive
from emma.runtime.release import implementation_fingerprint


class MorphingError(RuntimeError):
    """A morphing stage failed or its saved outputs cannot be verified."""


def run_schedule(context, step):
    """Follow the paper from source topology through subdivision to surface refinement."""
    import numpy as np

    paths = context.paths

    def fit(name, initial, checkpoint, iterations, routes):
        directory = checkpoint.parent.parent
        if name in ("warmup", "joint"):
            routes = {key: path for key, path in routes.items() if key != "hair2skin"}
        settings = schedule.fitting_settings(
            name, context.inputs, initial, directory, iterations, routes
        )
        step(name, checkpoint=checkpoint, settings=settings, routes=routes)

    # Mesh-guided initialization and initial optimization on the source topology.
    if paths.controls_dir.exists() and not (paths.stage_receipts / "initialize.json").exists():
        raise MorphingError(f"unverified controls at {paths.controls_dir}. Choose a fresh --run-id.")
    step("initialize", [paths.preblend_checkpoint, *(paths.controls_dir / name for name in controls.CONTROL_FILENAMES.values())])
    step("coverage", [paths.scale_dir / "gaussian_scale_expand.npy",
                      paths.scale_dir / "gaussian_scale_shrink.npy"])
    original = materialize.source_routes(context)
    initial_count = materialize.validate_routes(paths.preblend_checkpoint, original)
    if initial_count != materialize.checkpoint_count(context.inputs.checkpoint):
        raise MorphingError("initialization changed the number of Gaussians")
    fit("warmup", paths.preblend_checkpoint, paths.warmup_checkpoint,
        context.recipe.warmup_iterations, original)

    # Adaptive subdivision and joint geometry/appearance optimization.
    step("subdivide", [paths.birth_checkpoint, paths.birth_child_counts,
                       paths.birth_parent_lineage, paths.birth_lineage_slot],
         selection=(paths.selector_parents, paths.mean_radius, paths.stage_receipts / "select.json"))
    expanded = materialize.subdivided_routes(paths.joint_routes)
    step("child-maps", list(expanded.values()),
         action=lambda: materialize.extend_routes(context, original, expanded))
    fit("joint", paths.birth_checkpoint, paths.joint_checkpoint, context.recipe.joint_iterations, expanded)
    step("appearance", checkpoint=paths.sh0_checkpoint, routes=expanded)

    # The two hair passes share one mask, with different trainable attributes.
    hair = context.recipe.hair_to_skin
    mask = expanded["hair2skin"]
    apply_hair = np.count_nonzero(np.load(mask, allow_pickle=False) >= 0.5) >= hair.minimum_family_count
    if apply_hair:
        hair_routes = {"hair2skin": mask}
        fit("hair-appearance", paths.sh0_checkpoint, paths.hair_appearance_checkpoint,
            hair.appearance_iterations, hair_routes)
        fit("hair-surface", paths.hair_appearance_checkpoint, paths.hair_surface_checkpoint,
            hair.surface_iterations, hair_routes)
    step("refine-hair" if apply_hair else "refine", checkpoint=paths.final_checkpoint, routes=expanded)


def morph_avatar(plan: EditPlan, target: Supervision, *, gpu: int) -> Path:
    """Run the paper schedule. Each verified receipt depends on its predecessor."""
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise MorphingError("gpu must be a non-negative integer")
    case_key, run_id = plan.case.legacy_case_key, plan.run_id
    context = optimization_context(plan, target)
    paths = context.paths
    implementation = implementation_fingerprint(fitting_only=True)
    map_digest = sha256(context.inputs.map_manifest)
    previous = map_digest
    fitting_fingerprint = fingerprint({
        "implementation": implementation,
        "settings": context.recipe.fingerprint,
        "map_manifest": map_digest,
        "runtime": sha256(LOCK_PATH),
        "core_profile": sha256(EMMS_SOURCE_ROOT / "environment/linux/core.json"),
    })
    if os.path.lexists(paths.final_manifest):
        verify_final_checkpoint(context, fitting_fingerprint=fitting_fingerprint)
        return paths.final_manifest

    for directory in (paths.root, paths.stage_receipts, paths.logs):
        if directory.is_symlink():
            raise MorphingError(f"unsafe output directory: {directory}")
        directory.mkdir(parents=True, exist_ok=True)

    environment = build_environment(run_id=run_id, gpu=gpu, output_root=paths.root)
    # Workers inherit the paths already authenticated by the parent. They
    # retain independent CUDA processes and RNG state.
    environment["EMMA_OPTIMIZATION_INPUTS"] = json.dumps([vars(context.inputs), vars(paths)], default=str)

    def step(name, outputs=(), *, checkpoint=None, action=None, settings=None, routes=None, selection=()):
        """Authenticate each stage before allowing the next GPU worker to read it."""
        nonlocal previous
        if checkpoint is not None:
            outputs = [checkpoint]
        if settings is not None:
            settings_file = checkpoint.parent.parent / "settings.json"
            outputs.append(settings_file)
        receipt = paths.stage_receipts / f"{name}.json"
        inventory = [*outputs, *selection]
        signature = fingerprint({
            "stage": name, "previous": previous, "fitting": fitting_fingerprint,
            "outputs": [str(p) for p in inventory],
        })
        if stage_is_current(receipt, name, signature, inventory):
            print(f"[EMMA] Reusing {name}", flush=True)
        else:
            for path in (receipt, *outputs):
                if path.resolve() != path or os.path.lexists(path):
                    raise MorphingError(
                        f"unverified {name} output at {path}. Choose a fresh --run-id."
                    )
            records = []
            if action is not None:
                action()
            else:
                if settings is None:
                    argv = [PYTHON, "-m", "emma.optimization.stages", name]
                    if selection:
                        argv.append(signature)
                else:
                    artifacts.publish_settings(settings_file, settings, context.inputs, routes)
                    argv = [PYTHON, "-m", "emma.algorithms.morphing.optimizer.backend", settings_file]
                records.append(run_worker(
                    "OPT", name, argv, python=PYTHON, cwd=GA_ROOT,
                    environment=environment, log_root=paths.logs, timeout=10800,
                ))
            if routes is not None:
                materialize.validate_routes(checkpoint, routes)
            publish_stage_receipt(receipt=receipt, stage_id=name, recipe_fingerprint=signature,
                                  outputs=inventory, processes=records)
        previous = sha256(receipt)

    run_schedule(context, step)

    if implementation_fingerprint(fitting_only=True) != implementation:
        raise MorphingError("EMMA source changed during optimization. Choose a fresh --run-id.")
    document = {
        "status": "completed", "case_key": case_key, "run_id": run_id,
        "recipe_fingerprint": context.recipe.fingerprint,
        "fitting_fingerprint": fitting_fingerprint,
        "map_manifest_sha256": map_digest,
        "last_stage_sha256": previous,
        "artifacts": {"final_checkpoint": {
            "path": str(paths.final_checkpoint), "sha256": sha256(paths.final_checkpoint),
        }},
    }
    document["manifest_payload_sha256"] = fingerprint(document)
    write_exclusive(paths.final_manifest, (json.dumps(document, indent=2) + "\n").encode())
    return paths.final_manifest
