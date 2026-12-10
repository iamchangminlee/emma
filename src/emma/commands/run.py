"""Run one complete, serial, single-GPU EMMS case."""

from __future__ import annotations

import argparse
import json

from emma.development.planning import build_execution_plan
from emma.pipeline.full_workflow import (
    FULL_WORKFLOW_ERRORS,
    FullCaseRun,
    FullWorkflowError,
    prepare_and_run_map,
    run_full_case,
)


FULL_CASE_ERRORS = FULL_WORKFLOW_ERRORS
FullCaseRunError = FullWorkflowError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, prog="emma run")
    parser.add_argument("--case", required=True, dest="case_key")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="validate inputs and print the full stage/component plan without writing",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.plan:
            document = build_execution_plan(
                case_key=args.case_key,
                run_id=args.run_id,
                gpu=args.gpu,
                save_video=args.save_video,
            )
            print(json.dumps(document, sort_keys=True, indent=2))
            return 0
        result = run_full_case(
            case_key=args.case_key,
            run_id=args.run_id,
            gpu=args.gpu,
            batch_size=args.batch_size,
            save_video=args.save_video,
        )
        manifest = json.loads(result.optimization_manifest.read_text(encoding="utf-8"))
        print(f"Optimized avatar: {manifest['artifacts']['final_checkpoint']['path']}")
    except FULL_CASE_ERRORS as error:
        print(f"[EMMA-RUN-ERROR] {error}")
        return 2
    return 0


__all__ = [
    "FULL_CASE_ERRORS",
    "FullCaseRun",
    "FullCaseRunError",
    "build_parser",
    "main",
    "run_full_case",
]
