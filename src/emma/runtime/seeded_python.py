"""Seed Python, NumPy and PyTorch before importing a scientific target.

The target runs in this interpreter. CUDA kernels can still introduce small
numerical differences between runs.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import runpy
import sys
from typing import Sequence


class SeededPythonError(RuntimeError):
    """Raised when a scientific target cannot satisfy the seed contract."""


def seeded_argv(command: Sequence[str], seed: int) -> list[str]:
    """Run a Python script or module in the same process that initializes its RNGs."""
    return [command[0], "-m", "emma.runtime.seeded_python", "--seed", str(seed), "--", *command[1:]]


def initialize_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise SeededPythonError("seed must be a non-negative integer")
    expected_hash_seed = str(seed)
    if os.environ.get("PYTHONHASHSEED") != expected_hash_seed:
        raise SeededPythonError(
            f"PYTHONHASHSEED must equal the scientific seed ({expected_hash_seed})"
        )
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def execute_target(target: Sequence[str]) -> None:
    values = list(target)
    if values and values[0] == "--":
        values.pop(0)
    if not values:
        raise SeededPythonError("missing scientific Python target")
    if values[0] == "-m":
        if len(values) < 2 or not values[1]:
            raise SeededPythonError("missing module after -m")
        module = values[1]
        sys.argv = [module, *values[2:]]
        runpy.run_module(module, run_name="__main__", alter_sys=True)
        return
    if values[0].startswith("-"):
        raise SeededPythonError(f"unsupported Python target option: {values[0]}")
    script = Path(values[0]).resolve(strict=True)
    if not script.is_file() or script.is_symlink():
        raise SeededPythonError(f"missing or unsafe scientific script: {script}")
    sys.argv = [str(script), *values[1:]]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("target", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    initialize_seed(args.seed)
    execute_target(args.target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["SeededPythonError", "execute_target", "initialize_seed", "main", "seeded_argv"]
