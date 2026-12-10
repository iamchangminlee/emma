"""Create authenticated metric tables, image panels, and an optional HQ video."""

from __future__ import annotations

import argparse
from pathlib import Path

from emma.results.visualize import VisualizationError, create_comparison


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, prog="emma visualize")
    parser.add_argument("--case", required=True, dest="case_key")
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--recipe",
        action="append",
        dest="recipes",
        help=(
            "recipe to compare; repeat for multiple variants (default: full). "
            "Accepts full and official ablation names"
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--scope", choices=("neutral", "animation", "both"), default="both"
    )
    parser.add_argument("--neutral-camera", default="n01_upper-third")
    parser.add_argument("--animation-camera", default="n03_upper-third")
    parser.add_argument("--animation-frame", type=int, default=0)
    parser.add_argument("--panel-width", type=int, default=512)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--video-fps", type=int, default=25)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = create_comparison(
            case_key=args.case_key,
            run_id=args.run_id,
            recipe_names=args.recipes or ["full"],
            output=args.output,
            scope=args.scope,
            neutral_camera=args.neutral_camera,
            animation_camera=args.animation_camera,
            animation_frame=args.animation_frame,
            panel_width=args.panel_width,
            save_video=args.video,
            video_fps=args.video_fps,
        )
    except VisualizationError as error:
        print(f"[EMMA-VISUALIZE-ERROR] {error}")
        return 2
    print(f"[EMMA-VISUALIZE-OK] manifest={manifest}")
    return 0


__all__ = ["build_parser", "main"]
