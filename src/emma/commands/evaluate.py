"""Compute or safely resume the fixed Full-model paper metrics for one case."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from emma.pipeline.candidate_case import CandidateCaseError, plan_candidate_case
from emma.pipeline.native_evaluation import (
    NativeEvaluationError,
    run_native_coverage,
    run_native_gcd,
    run_native_image_metrics,
)


class EvaluateError(RuntimeError):
    """Raised when a Full evaluation request is structurally invalid."""


@dataclass(frozen=True)
class FullEvaluation:
    image_metrics_receipt: Path
    gcd_receipt: Path
    coverage_receipt: Path


def evaluate_full_case(
    *, case_key: str, run_id: str, gpu: int = 0, batch_size: int = 16
) -> FullEvaluation:
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise EvaluateError("gpu must be a non-negative integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise EvaluateError("batch_size must be a positive integer")
    plan_candidate_case(case_key=case_key, run_id=run_id)
    image = run_native_image_metrics(
        case_key=case_key,
        run_id=run_id,
        gpu=gpu,
        batch_size=batch_size,
    )
    gcd = run_native_gcd(case_key=case_key, run_id=run_id, gpu=gpu)
    coverage = run_native_coverage(case_key=case_key, run_id=run_id, gpu=gpu)
    return FullEvaluation(
        image_metrics_receipt=image,
        gcd_receipt=gcd,
        coverage_receipt=coverage,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, prog="emma evaluate")
    parser.add_argument("--case", required=True, dest="case_key")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = evaluate_full_case(
            case_key=args.case_key,
            run_id=args.run_id,
            gpu=args.gpu,
            batch_size=args.batch_size,
        )
    except (CandidateCaseError, NativeEvaluationError, EvaluateError) as error:
        print(f"[EMMA-EVALUATE-ERROR] {error}")
        return 2
    print(f"[EMMA-IMAGE-METRICS-OK] receipt={result.image_metrics_receipt}")
    print(f"[EMMA-GCD-OK] receipt={result.gcd_receipt}")
    print(f"[EMMA-COVERAGE-OK] receipt={result.coverage_receipt}")
    print(f"[EMMA-EVALUATE-OK] case={args.case_key} run_id={args.run_id}")
    return 0


__all__ = ["EvaluateError", "FullEvaluation", "build_parser", "evaluate_full_case", "main"]
