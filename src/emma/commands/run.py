"""Run one complete, serial, single-GPU EMMS case."""

from __future__ import annotations

import argparse
import json

from emma.pipeline.plan import build_execution_plan
from emma.pipeline.full_workflow import FULL_WORKFLOW_ERRORS, run_full_case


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
        help="show the stages and paths for the case without running it",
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
    except FULL_WORKFLOW_ERRORS as error:
        print(f"[EMMA-RUN-ERROR] {error}")
        return 2
    return 0
