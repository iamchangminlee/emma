"""Fit one approved target PNG into the authenticated EMMS target handoff.

Target-image generation and selection remain outside this deterministic
command.  Starting from that SHA-bound image, this command performs depth and
normal estimation, VHAP/GA fitting, mesh and texture refinement, 17-view FLUX2
completion, and UV consensus without network access.
"""

from __future__ import annotations

import argparse
import json
import os

from emma.pipeline.candidate_case import (
    CandidateCaseError,
    plan_candidate_case,
    verify_prepared_candidate_case,
)
from emma.preprocessing.workflow import TargetPreprocessError, run_target_preprocess


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, prog="emma preprocess")
    parser.add_argument("--case", required=True, dest="case_key")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--plan",
        action="store_true",
        help="validate inputs and print the immutable handoff plan without writing",
    )
    action.add_argument(
        "--verify",
        action="store_true",
        help="require and authenticate an already published handoff receipt",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        plan = plan_candidate_case(case_key=args.case_key, run_id=args.run_id)
        if args.plan:
            print(json.dumps(plan.to_dict(), sort_keys=True, indent=2))
            return 0
        if os.path.lexists(plan.preprocess_manifest):
            manifest = verify_prepared_candidate_case(plan)
            print(f"[EMMA-PREPROCESS-VERIFIED] manifest={manifest}")
            return 0
        if args.verify:
            raise CandidateCaseError(
                f"preprocess manifest does not exist: {plan.preprocess_manifest}"
            )
        manifest = run_target_preprocess(plan, gpu=args.gpu)
        print(f"[EMMA-PREPROCESS-OK] manifest={manifest}")
        return 0
    except (CandidateCaseError, TargetPreprocessError) as error:
        print(f"[EMMA-PREPROCESS-ERROR] {error}")
        return 2


__all__ = ["build_parser", "main"]
