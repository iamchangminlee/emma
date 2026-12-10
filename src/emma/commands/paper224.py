"""Run or resume the complete 224-case Full-v11 paper regression."""

from __future__ import annotations

import argparse
import json

from emma.pipeline.paper224 import create_manifest, run_paper224


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, prog="emma paper224")
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--summarize", action="store_true", help="aggregate completed evaluations without GPU work")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        if arguments.summarize:
            from emma.results.paper224_validation import summarize_manifest
            print(json.dumps(summarize_manifest(create_manifest(arguments.batch_id)), indent=2))
            return 0
        run_paper224(
            batch_id=arguments.batch_id,
            gpu=arguments.gpu,
            batch_size=arguments.batch_size,
            save_video=arguments.save_video,
            keep_going=not arguments.stop_on_error,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"[EMMA-PAPER224-ERROR] {error}")
        return 2
    return 0


__all__ = ["build_parser", "main"]
