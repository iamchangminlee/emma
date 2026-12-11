"""Apply editability maps, subdivide the avatar, and refine its visible surface."""

from __future__ import annotations

import json
import os
from pathlib import Path

from emma.algorithms.editability.routes import controls, materialize
from emma.algorithms.morphing.optimizer import artifacts, schedule
from emma.optimization.context import OptimizationContext, optimization_context, verify_final_checkpoint
from emma.optimization.process import (
    PYTHON, build_optimization_environment, publish_stage_receipt, GA_ROOT,
    sha256, stage_is_current,
)
from emma.paths import EMMS_SOURCE_ROOT
from emma.pipeline.inputs import EditPlan
from emma.runtime.dependency_lock import LOCK_PATH
from emma.runtime.seeded_python import run_worker
from emma.runtime.integrity import fingerprint, write_exclusive
from emma.runtime.release import implementation_fingerprint


class MorphingError(RuntimeError):
    """A morphing stage failed or its saved outputs cannot be verified."""


def _hair_route_outputs(context: OptimizationContext) -> list[Path]:
    names = (
        "gaussian_src_pres.npy",
        "gaussian_geo_edit.npy",
        "gaussian_app_edit.npy",
        "gaussian_opacity_edit.npy",
        "gaussian_scale_expand.npy",
        "gaussian_scale_shrink.npy",
    )
    return [
        context.paths.hair_summary,
        context.paths.hair_family_mask,
        *(context.paths.hair_appearance_routes / name for name in names),
        *(context.paths.hair_surface_routes / name for name in names),
    ]


def _hair_decision(context: OptimizationContext) -> tuple[str, int]:
    try:
        summary = json.loads(context.paths.hair_summary.read_text(encoding="utf-8"))
        decision = str(summary["decision"]).strip().lower()
        family_count = int(summary["family_count"])
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise MorphingError("invalid hair2skin route summary") from error
    if summary.get("schema_version") != 2 or decision not in {"apply", "skip"}:
        raise MorphingError("unsupported hair2skin route summary contract")
    if family_count < 0:
        raise MorphingError("negative hair2skin family count")
    minimum = context.recipe.hair_to_skin.minimum_family_count
    if (decision == "apply") != (family_count >= minimum):
        raise MorphingError("hair2skin decision and family count disagree")
    return decision, family_count


def morph_avatar(plan: EditPlan, records: dict[str, Path], *, gpu: int) -> Path:
    """Run the paper schedule. Each verified receipt depends on its predecessor."""
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise MorphingError("gpu must be a non-negative integer")
    case_key, run_id = plan.case.legacy_case_key, plan.run_id
    context = optimization_context(plan, records)
    paths = context.paths
    implementation = implementation_fingerprint()
    previous = sha256(context.inputs.map_manifest)
    fitting_fingerprint = fingerprint({
        "implementation": implementation,
        "settings": context.recipe.fingerprint,
        "map_manifest": previous,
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

    environment = build_optimization_environment(context, run_id=run_id, gpu=gpu)
    # Workers inherit the paths already authenticated by the parent. They
    # retain independent CUDA processes and RNG state.
    environment["EMMA_OPTIMIZATION_INPUTS"] = json.dumps([vars(context.inputs), vars(paths)], default=str)

    def step(name, outputs, *, action=None, optimizer=None, routes=None):
        nonlocal previous
        receipt = paths.stage_receipts / f"{name}.json"
        signature = fingerprint({
            "stage": name, "previous": previous, "fitting": fitting_fingerprint,
            "outputs": [str(p) for p in outputs],
        })
        if stage_is_current(receipt, signature):
            print(f"[EMMA] Reusing {name}", flush=True)
        else:
            for path in (receipt, *outputs):
                if os.path.lexists(path):
                    raise MorphingError(
                        f"unverified {name} output at {path}. Choose a fresh --run-id."
                    )
            records = []
            if action is not None:
                action()
            else:
                if optimizer is None:
                    argv = [PYTHON, "-m", "emma.optimization.stages", name]
                else:
                    records.append(artifacts.publish_routecore_recipe(optimizer))
                    argv = optimizer.command
                records.append(run_worker(
                    "OPT", name, argv, python=PYTHON, cwd=GA_ROOT,
                    environment=environment, log_root=paths.logs, timeout=10800,
                ))
            if routes is not None:
                materialize.validate_route_overrides(checkpoint=outputs[0], route_dir=routes)
            publish_stage_receipt(receipt=receipt, stage_id=name, recipe_fingerprint=signature,
                                  outputs=outputs, processes=records)
        previous = sha256(receipt)

    def prepare_maps(subdivided):
        directory = paths.joint_routes if subdivided else paths.warmup_routes
        step("child-maps" if subdivided else "source-maps",
             [directory / filename for filename in materialize.ROUTE_OVERRIDE_FILENAMES.values()],
             action=lambda: materialize.materialize_routes(context, subdivided=subdivided))

    def fit(stage, checkpoint, routes):
        folder = stage.inputs.model_path
        step(stage.stage_name, [checkpoint, folder / "routecore_recipe.json"],
             optimizer=stage, routes=routes)

    # Mesh-guided initialization and initial optimization on the source topology.
    step("controls", [paths.controls_dir / name for name in (
        "summary.json", "gaussian_source_anchor_geo_edit.npy", "gaussian_source_anchor_app_edit.npy",
        "gaussian_source_anchor_opacity_edit.npy", "gaussian_source_alpha_preserve.npy",
        "gaussian_splat_transport_mask.npy", "gaussian_splat_transport_target_local.npy",
        "gaussian_hair2skin_volume.npy",
    )], action=lambda: controls.build_route_controls(
        route_dir=context.inputs.route_dir, source_checkpoint=context.inputs.checkpoint,
        output_dir=paths.controls_dir,
        parameters=controls.RouteControlParameters(geo_opacity_release=1.0, app_opacity_release=0.0),
    ))
    step("initialize", [paths.preblend_checkpoint])
    step("coverage", [paths.scale_dir / "gaussian_scale_expand.npy",
                      paths.scale_dir / "gaussian_scale_shrink.npy"])
    prepare_maps(False)
    fit(schedule.warmup_stage(context), paths.warmup_checkpoint, paths.warmup_routes)

    # Adaptive subdivision and joint geometry/appearance optimization.
    step("select", [paths.selector_parents, paths.mean_radius])
    step("subdivide", [paths.birth_checkpoint, paths.birth_child_counts,
                       paths.birth_parent_lineage, paths.birth_lineage_slot])
    prepare_maps(True)
    fit(schedule.joint_stage(context), paths.joint_checkpoint, paths.joint_routes)
    environment["GSEDIT_ROUTE_DIR"] = str(paths.joint_routes)
    step("appearance", [paths.sh0_checkpoint], routes=paths.joint_routes)

    # Resolve exposed skin where source hair recedes, then refine surface coverage.
    step("hair-mask", _hair_route_outputs(context))
    decision, _ = _hair_decision(context)
    if decision == "apply":
        fit(schedule.hair_appearance_stage(context), paths.hair_appearance_checkpoint, paths.joint_routes)
        step("hair-normals", [paths.hair_normal_checkpoint, paths.hair_normal_summary])
        fit(schedule.hair_surface_stage(context), paths.hair_surface_checkpoint, paths.joint_routes)
    step("refine-hair" if decision == "apply" else "refine",
         [paths.final_checkpoint], routes=paths.joint_routes)

    if implementation_fingerprint() != implementation:
        raise MorphingError("EMMA source changed during optimization. Choose a fresh --run-id.")
    document = {
        "status": "completed", "case_key": case_key, "run_id": run_id,
        "recipe_fingerprint": context.recipe.fingerprint,
        "fitting_fingerprint": fitting_fingerprint,
        "last_stage_sha256": previous,
        "artifacts": {"final_checkpoint": {
            "path": str(paths.final_checkpoint), "sha256": sha256(paths.final_checkpoint),
        }},
    }
    document["manifest_payload_sha256"] = fingerprint(document)
    write_exclusive(paths.final_manifest, (json.dumps(document, indent=2) + "\n").encode())
    return paths.final_manifest
