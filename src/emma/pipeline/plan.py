"""Read-only execution plans for the paper recipe."""

from __future__ import annotations

from typing import Any

from emma.method.components import component_inventory
from emma.method.objectives import objective_inventory
from emma.optimization.paper_recipe import FULL_V11_RECIPE, FullV11Recipe
from emma.pipeline.candidate_case import plan_candidate_case


WORKFLOW_STAGES = (
    "prepare-selected-target-handoff",
    "compute-editability-and-preservation-maps",
    "optimize-warmup",
    "select-parents-and-create-children",
    "joint-refinement",
    "sh0-finish",
    "hair-surface-refinement",
    "first-surface-finish",
    "render-neutral",
    "render-animation",
    "compute-clip-styleid",
    "compute-neutral-gcd",
    "compute-animation-coverage",
)


def build_execution_plan(
    *,
    case_key: str,
    run_id: str,
    gpu: int,
    save_video: bool,
    recipe: FullV11Recipe = FULL_V11_RECIPE,
) -> dict[str, Any]:
    """Resolve every input and output path without creating run artifacts."""

    plan = plan_candidate_case(
        case_key=case_key,
        run_id=run_id,
        recipe_id=recipe.recipe_id,
    )
    return {
        "schema_version": 1,
        "kind": "emms.execution-plan",
        "mode": "canonical-full-v11",
        "canonical_full_v11": True,
        "case": plan.case.to_dict(),
        "run_id": run_id,
        "gpu": gpu,
        "save_video": save_video,
        "recipe": {
            "recipe_id": recipe.recipe_id,
            "fingerprint": recipe.fingerprint,
            "random_seed": recipe.random_seed,
            "parent_recipe_id": None,
            "parent_fingerprint": None,
        },
        "experiment": None,
        "paths": {
            "case_root": str(plan.case_root),
            "preprocess": str(plan.preprocess_manifest),
            "map": str(plan.map_root),
            "optimization": str(plan.optimization_root),
            "evaluation": str(plan.evaluation_root),
        },
        "input_record_count": len(plan.records),
        "workflow_stages": list(WORKFLOW_STAGES),
        "method_components": list(component_inventory()),
        "objective_hooks": list(objective_inventory()),
        "next_command": (
            f"python emma.py run --case {case_key} --run-id {run_id} --gpu {gpu}"
            + (" --save-video" if save_video else "")
        ),
    }


__all__ = ["WORKFLOW_STAGES", "build_execution_plan"]
