"""Readable, fixed-order workflow for one Full-v11 EMMS case.

This module owns orchestration only.  Scientific work remains in the native
map, optimization, render, and metric modules.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from emma.optimization.recipes import FULL_RECIPE_ID
from emma.pipeline.candidate_case import (
    CandidateCaseError,
    plan_candidate_case,
    verify_prepared_candidate_case,
)
from emma.preprocessing.process import PreprocessProcessError
from emma.preprocessing.workflow import TargetPreprocessError, run_target_preprocess
from emma.pipeline.native_evaluation import (
    NativeEvaluationError,
    run_native_coverage,
    run_native_gcd,
    run_native_image_metrics,
    run_native_render,
    run_native_source_render,
)
from emma.pipeline.native_map import (
    NativeMapError,
    run_native_map,
    verify_native_map_manifest,
)
from emma.pipeline.native_optimization import (
    NativeOptimizationError,
    run_native_optimization,
)
from emma.runtime.media_runtime import MediaRuntimeError, verify_media_runtime


class FullWorkflowError(RuntimeError):
    """Raised when an existing run cannot be resumed without ambiguity."""


@dataclass(frozen=True)
class FullCaseRun:
    """Paths produced by one completed Full-v11 workflow."""

    case_key: str
    run_id: str
    optimization_manifest: Path
    image_metrics_receipt: Path
    gcd_receipt: Path
    coverage_receipt: Path


FULL_WORKFLOW_ERRORS = (
    FullWorkflowError,
    CandidateCaseError,
    NativeMapError,
    NativeOptimizationError,
    NativeEvaluationError,
    PreprocessProcessError,
    TargetPreprocessError,
)


def _safe_existing_file(path: Path, *, label: str) -> bool:
    if not os.path.lexists(path):
        return False
    if not path.is_file() or path.is_symlink():
        raise FullWorkflowError(f"unsafe existing {label}: {path}")
    return True


def _safe_existing_directory(path: Path, *, label: str) -> bool:
    if not os.path.lexists(path):
        return False
    if not path.is_dir() or path.is_symlink():
        raise FullWorkflowError(f"unsafe existing {label}: {path}")
    return True


def _verified_skip(label: str, path: Path) -> None:
    print(f"[EMMA-RUN] stage={label} status=resume path={path}", flush=True)


def prepare_and_run_map(
    *,
    case_key: str,
    run_id: str,
    gpu: int,
    recipe_id: str = FULL_RECIPE_ID,
    review: bool = True,
) -> None:
    """Prepare inputs and execute or authenticate the map graph."""

    plan = plan_candidate_case(
        case_key=case_key,
        run_id=run_id,
        recipe_id=recipe_id,
    )
    if _safe_existing_file(plan.preprocess_manifest, label="preprocess manifest"):
        verify_prepared_candidate_case(plan)
        _verified_skip("prepare", plan.preprocess_manifest)
    else:
        manifest = run_target_preprocess(plan, gpu=gpu, review=review)
        print(f"[EMMA-RUN] stage=prepare status=ok manifest={manifest}", flush=True)

    if _safe_existing_directory(plan.map_root, label="map root"):
        manifest = plan.map_root / "map_manifest.json"
        if not _safe_existing_file(manifest, label="map manifest"):
            raise FullWorkflowError(
                "map output is incomplete and cannot be overwritten safely; "
                f"use a new run id or inspect {plan.map_root}"
            )
        verify_native_map_manifest(
            manifest,
            run_id=run_id,
            recipe_id=recipe_id,
        )
        _verified_skip("map", manifest)
    else:
        manifest = run_native_map(
            case_key=case_key,
            run_id=run_id,
            gpu=gpu,
            recipe_id=recipe_id,
        )
        print(f"[EMMA-RUN] stage=map status=ok manifest={manifest}", flush=True)


def _validate_request(
    *,
    gpu: int,
    batch_size: int,
    save_video: bool,
) -> None:
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise FullWorkflowError("gpu must be a non-negative integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise FullWorkflowError("batch_size must be positive")
    if save_video:
        try:
            verify_media_runtime()
        except MediaRuntimeError as error:
            raise FullWorkflowError(
                f"--save-video requires the sealed media runtime: {error}"
            ) from error


def edit_avatar(*, case_key: str, run_id: str, gpu: int, review: bool = True) -> Path:
    """Fit the target, build the editability maps and save the optimized avatar."""
    prepare_and_run_map(case_key=case_key, run_id=run_id, gpu=gpu, review=review)

    warmup = run_native_optimization(
        case_key=case_key,
        run_id=run_id,
        gpu=gpu,
        through="warmup",
    )
    print(f"[EMMA-RUN] stage=optimize-warmup status=ok receipt={warmup}", flush=True)

    optimization_manifest = run_native_optimization(
        case_key=case_key,
        run_id=run_id,
        gpu=gpu,
        through="final",
    )
    print(
        "[EMMA-RUN] stage=optimize-final status=ok "
        f"manifest={optimization_manifest}",
        flush=True,
    )

    return optimization_manifest


def run_full_case(
    *,
    case_key: str,
    run_id: str,
    gpu: int = 0,
    batch_size: int = 16,
    save_video: bool = False,
) -> FullCaseRun:
    """Execute or safely resume the Full-v11 workflow in fixed order."""

    if case_key.startswith("custom/"):
        raise FullWorkflowError("custom avatars use emma edit; emma run includes paper evaluation")
    _validate_request(
        gpu=gpu,
        batch_size=batch_size,
        save_video=save_video,
    )
    print(
        f"[EMMA-RUN] case={case_key} run_id={run_id} gpu={gpu} status=starting",
        flush=True,
    )
    optimization_manifest = edit_avatar(case_key=case_key, run_id=run_id, gpu=gpu)

    for scope in ("neutral", "animation"):
        source_receipt = run_native_source_render(
            case_key=case_key,
            run_id=run_id,
            scope=scope,
            gpu=gpu,
        )
        print(
            f"[EMMA-RUN] stage=render-source scope={scope} "
            f"status=ok receipt={source_receipt}",
            flush=True,
        )
        render_receipt = run_native_render(
            case_key=case_key,
            run_id=run_id,
            scope=scope,
            gpu=gpu,
            save_video=save_video,
        )
        print(
            f"[EMMA-RUN] stage=render-edited scope={scope} "
            f"status=ok receipt={render_receipt}",
            flush=True,
        )

    image_metrics_receipt = run_native_image_metrics(
        case_key=case_key,
        run_id=run_id,
        gpu=gpu,
        batch_size=batch_size,
    )
    gcd_receipt = run_native_gcd(case_key=case_key, run_id=run_id, gpu=gpu)
    coverage_receipt = run_native_coverage(
        case_key=case_key,
        run_id=run_id,
        gpu=gpu,
    )
    result = FullCaseRun(
        case_key=case_key,
        run_id=run_id,
        optimization_manifest=optimization_manifest,
        image_metrics_receipt=image_metrics_receipt,
        gcd_receipt=gcd_receipt,
        coverage_receipt=coverage_receipt,
    )
    evaluation_root = plan_candidate_case(
        case_key=case_key,
        run_id=run_id,
    ).evaluation_root
    print(
        f"[EMMA-RUN-OK] case={case_key} run_id={run_id} "
        f"evaluation_root={evaluation_root}",
        flush=True,
    )
    return result


__all__ = [
    "FULL_WORKFLOW_ERRORS",
    "FullCaseRun",
    "FullWorkflowError",
    "prepare_and_run_map",
    "run_full_case",
]
