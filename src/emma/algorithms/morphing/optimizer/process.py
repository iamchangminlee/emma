"""Build the backend command that runs inside EMMA's seeded Python process."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from emma.optimization.process import GA_ROOT, PYTHON


class RouteCoreProcessError(RuntimeError):
    """Raised when a command is not the frozen GA RouteCore executable."""


def process_command(optimizer_argv: Sequence[str | Path]) -> list[str]:
    """Keep the optimizer in the interpreter seeded by run_command."""
    command = list(map(str, optimizer_argv))
    if len(command) < 3:
        raise RouteCoreProcessError("incomplete GA optimizer command")
    if Path(command[0]) != PYTHON:
        raise RouteCoreProcessError("RouteCore must use the frozen Python")
    if Path(command[1]) != GA_ROOT / "optimize_character.py":
        raise RouteCoreProcessError("RouteCore must use the frozen GA optimizer")
    if "--skip_animation" not in command:
        raise RouteCoreProcessError("RouteCore must not use animation supervision")
    return [
        command[0],
        "-m",
        "emma.algorithms.morphing.optimizer.backend",
        "--optimizer-script",
        command[1],
        "--",
        *command[2:],
    ]
