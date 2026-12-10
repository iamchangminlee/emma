"""Derive the fixed neutral-face side-camera motion from source timestep zero."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ZERO_FIELDS = ("jaw_pose", "eyes_pose", "expr")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data = dict(np.load(args.source))
    for key in ZERO_FIELDS:
        if key in data:
            data[key] = np.zeros_like(data[key])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **data)
    summary = {
        "source_full_motion_npz": str(args.source),
        "output_npz": str(args.output),
        "kept_source_fields": ["translation", "rotation", "neck_pose"],
        "zeroed_fields": [
            key
            for key in (*ZERO_FIELDS, "dynamic_offset")
            if key in data or key == "dynamic_offset"
        ],
        "note": "Side cameras keep source t0 rigid pose with neutral face/expression.",
    }
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

