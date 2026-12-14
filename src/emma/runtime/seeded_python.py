"""Run each GPU stage offline with the same Python, NumPy and PyTorch seed."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import runpy
import subprocess
import sys
from typing import Mapping, Sequence

from emma.paths import NETWORK_PREFIX


class SeededPythonError(RuntimeError):
    """Invalid Python target or seed."""


class WorkerError(RuntimeError):
    """Raised when a pipeline worker fails."""

    def __init__(self, message: str, *, log: Path | None = None):
        super().__init__(message)
        self.log = log


def run_worker(
    group: str,
    stage_id: str,
    argv: Sequence[str | Path],
    *,
    python: Path,
    cwd: Path,
    environment: Mapping[str, str],
    log_root: Path,
    timeout: int,
) -> None:
    """Run one offline GPU stage and keep its log for safe retries."""
    seed = environment["PYTHONHASHSEED"]
    effective = [*NETWORK_PREFIX, python, "-m", "emma.runtime.seeded_python", "--seed", seed, *argv]
    log_root.mkdir(parents=True, exist_ok=True)
    log = log_root / f"{stage_id}.log"
    for attempt in range(1, 1000):
        if not os.path.lexists(log):
            break
        log = log_root / f"{stage_id}.retry-{attempt:03d}.log"
    prefix = f"[EMMA-{group}] stage={stage_id}"
    print(f"{prefix} status=running log={log}", flush=True)
    with log.open("xb") as stream:
        completed = subprocess.run(
            effective, cwd=cwd, env=environment, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT, timeout=timeout,
        )
        stream.flush()
        os.fsync(stream.fileno())
    if completed.returncode:
        raise WorkerError(
            f"{stage_id} failed (exit {completed.returncode}). See {log}",
            log=log,
        )
    print(f"{prefix} status=ok", flush=True)


def initialize_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise SeededPythonError("seed must be a non-negative integer")
    expected_hash_seed = str(seed)
    if os.environ.get("PYTHONHASHSEED") != expected_hash_seed:
        raise SeededPythonError(
            f"PYTHONHASHSEED must equal the worker seed ({expected_hash_seed})"
        )
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("module")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    initialize_seed(args.seed)
    sys.argv = [args.module, *args.arguments]
    runpy.run_module(args.module, run_name="__main__", alter_sys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
