"""Fixed-order workflow for one official EMMS ablation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from emma.optimization.recipes import (
    FULL_RECIPE_ID,
    OFFICIAL_ABLATIONS,
    OfficialAblation,
)
from emma.pipeline.candidate_case import plan_candidate_case
from emma.pipeline.full_workflow import FullWorkflowError, prepare_and_run_map
from emma.pipeline.native_evaluation import (
    run_native_coverage,
    run_native_gcd,
    run_native_image_metrics,
    run_native_render,
    run_native_source_render,
)
from emma.pipeline.native_optimization import run_native_optimization


AblationDefinition = OfficialAblation
ABLATION_DEFINITIONS = OFFICIAL_ABLATIONS
ABLATION_TO_RECIPE = MappingProxyType(
    {
        name: definition.recipe_id
        for name, definition in ABLATION_DEFINITIONS.items()
    }
)


@dataclass(frozen=True)
class AblationCaseRun:
    """Paths produced by one completed official ablation workflow."""

    ablation: str
    case_key: str
    run_id: str
    optimization_manifest: Path
    image_metrics_receipt: Path
    gcd_receipt: Path | None
    coverage_receipt: Path | None


def _validate_request(
    *,
    ablation: str,
    gpu: int,
    batch_size: int,
) -> AblationDefinition:
    try:
        definition = ABLATION_DEFINITIONS[ablation]
    except KeyError as error:
        raise FullWorkflowError(
            f"unsupported executable ablation: {ablation!r}"
        ) from error
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise FullWorkflowError("gpu must be a non-negative integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise FullWorkflowError("batch_size must be positive")
    return definition


def _run_warmup(
    *,
    case_key: str,
    run_id: str,
    gpu: int,
    recipe_id: str,
) -> Path:
    prepare_and_run_map(
        case_key=case_key,
        run_id=run_id,
        gpu=gpu,
        recipe_id=recipe_id,
    )
    warmup = run_native_optimization(
        case_key=case_key,
        run_id=run_id,
        gpu=gpu,
        through="warmup",
        recipe_id=recipe_id,
    )
    print(f"[EMMA-ABLATION] stage=warmup status=ok receipt={warmup}", flush=True)
    return warmup


def run_ablation_case(
    *,
    ablation: str,
    case_key: str,
    run_id: str,
    gpu: int = 0,
    batch_size: int = 16,
) -> AblationCaseRun:
    """Execute or safely resume one official ablation case."""

    definition = _validate_request(
        ablation=ablation,
        gpu=gpu,
        batch_size=batch_size,
    )
    recipe_id = definition.recipe_id
    print(
        f"[EMMA-ABLATION] ablation={ablation} case={case_key} run_id={run_id} "
        f"gpu={gpu} status=starting",
        flush=True,
    )
    if definition.paired_full_warmup:
        paired = _run_warmup(
            case_key=case_key,
            run_id=run_id,
            gpu=gpu,
            recipe_id=FULL_RECIPE_ID,
        )
        print(
            "[EMMA-ABLATION] stage=paired-full-warmup "
            f"status=ok receipt={paired}",
            flush=True,
        )
    _run_warmup(
        case_key=case_key,
        run_id=run_id,
        gpu=gpu,
        recipe_id=recipe_id,
    )
    optimization_manifest = run_native_optimization(
        case_key=case_key,
        run_id=run_id,
        gpu=gpu,
        through="final",
        recipe_id=recipe_id,
    )
    for render in (run_native_source_render, run_native_render):
        render(
            case_key=case_key,
            run_id=run_id,
            scope=definition.evaluation_scope,
            gpu=gpu,
            recipe_id=recipe_id,
        )
    image_metrics = run_native_image_metrics(
        case_key=case_key,
        run_id=run_id,
        gpu=gpu,
        batch_size=batch_size,
        recipe_id=recipe_id,
        scope=definition.evaluation_scope,
    )
    gcd = (
        run_native_gcd(
            case_key=case_key,
            run_id=run_id,
            gpu=gpu,
            recipe_id=recipe_id,
        )
        if definition.compute_gcd
        else None
    )
    coverage = (
        run_native_coverage(
            case_key=case_key,
            run_id=run_id,
            gpu=gpu,
            recipe_id=recipe_id,
        )
        if definition.compute_coverage
        else None
    )
    result = AblationCaseRun(
        ablation=ablation,
        case_key=case_key,
        run_id=run_id,
        optimization_manifest=optimization_manifest,
        image_metrics_receipt=image_metrics,
        gcd_receipt=gcd,
        coverage_receipt=coverage,
    )
    root = plan_candidate_case(
        case_key=case_key,
        run_id=run_id,
        recipe_id=recipe_id,
    ).evaluation_root
    print(f"[EMMA-ABLATION-OK] evaluation_root={root}", flush=True)
    return result


__all__ = [
    "ABLATION_DEFINITIONS",
    "ABLATION_TO_RECIPE",
    "AblationCaseRun",
    "AblationDefinition",
    "run_ablation_case",
]
