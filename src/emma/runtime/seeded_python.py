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
import subprocess
import sys
from typing import Any, Mapping, Sequence

from emma.paths import NETWORK_PREFIX
from emma.runtime.integrity import sha256_file


class SeededPythonError(RuntimeError):
    """Raised when a scientific target cannot satisfy the seed contract."""


def seeded_argv(command: Sequence[str], seed: int) -> list[str]:
    """Run a Python script or module in the same process that initializes its RNGs."""
    return [command[0], "-m", "emma.runtime.seeded_python", "--seed", str(seed), "--", *command[1:]]


class WorkerError(RuntimeError):
    """Raised when a pipeline worker fails."""

    def __init__(
        self,
        message: str,
        *,
        stage_id: str | None = None,
        log: Path | None = None,
        returncode: int | None = None,
    ) -> None:
        super().__init__(message)
        self.stage_id = stage_id
        self.log = log
        self.returncode = returncode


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
) -> dict[str, Any]:
    """Run one offline GPU stage and keep its log for safe retries."""
    command = [str(value) for value in argv]
    if not command or Path(command[0]) != python:
        raise WorkerError(f"{stage_id} must use {python}")
    if any("/EMS4D/" in value or value.endswith("/EMS4D") for value in command):
        raise WorkerError(f"{stage_id} refers to the private research workspace")
    seed = int(environment["PYTHONHASHSEED"])
    if seed < 0 or seed != int(environment.get("EMMS_RANDOM_SEED", seed)):
        raise WorkerError(f"invalid or inconsistent random seed for {stage_id}")
    seeded = seeded_argv(command, seed)
    effective = [*NETWORK_PREFIX, *seeded]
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
            stage_id=stage_id, log=log, returncode=completed.returncode,
        )
    print(f"{prefix} status=ok", flush=True)
    return {
        "stage_id": stage_id,
        "argv": command,
        "random_seed": seed,
        "seeded_argv": seeded,
        "network_argv": effective,
        "cwd": str(cwd),
        "returncode": completed.returncode,
        "log": str(log),
        "log_sha256": sha256_file(log),
    }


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
