"""CLI for one official EMMS ablation on one GPU."""

from __future__ import annotations

import argparse

from emma.pipeline.ablation_workflow import (
    ABLATION_DEFINITIONS,
    ABLATION_TO_RECIPE,
    AblationCaseRun,
    AblationDefinition,
    run_ablation_case,
)
from emma.pipeline.full_workflow import FULL_WORKFLOW_ERRORS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, prog="emma ablation")
    parser.add_argument("--name", required=True, choices=tuple(ABLATION_DEFINITIONS))
    parser.add_argument("--case", required=True, dest="case_key")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_ablation_case(
            ablation=args.name,
            case_key=args.case_key,
            run_id=args.run_id,
            gpu=args.gpu,
            batch_size=args.batch_size,
        )
    except FULL_WORKFLOW_ERRORS as error:
        print(f"[EMMA-ABLATION-ERROR] {error}")
        return 2
    return 0


__all__ = [
    "ABLATION_TO_RECIPE",
    "ABLATION_DEFINITIONS",
    "AblationDefinition",
    "AblationCaseRun",
    "build_parser",
    "main",
    "run_ablation_case",
]
