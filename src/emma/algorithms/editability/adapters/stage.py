"""Shared dependency-identity installation for exact whole-stage ports."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Sequence, TypeVar

ErrorType = TypeVar("ErrorType", bound=RuntimeError)


def load_reference_stage(
    argv: Sequence[str] | None,
    expected: Path,
    module_name: str,
    error_type: type[ErrorType],
) -> tuple[ModuleType, Path, list[str]]:
    """Validate the dependency path before loading and forwarding stage arguments."""

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--reference-script", type=Path, required=True)
    parser.add_argument("stage_argv", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    reference_path = args.reference_script.resolve()
    if reference_path != expected.resolve():
        raise error_type(f"unexpected reference script: {reference_path}")
    spec = importlib.util.spec_from_file_location(module_name, reference_path)
    if spec is None or spec.loader is None:
        raise error_type(f"cannot load reference stage: {reference_path}")
    detached = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(detached)
    stage_argv = list(args.stage_argv)
    if stage_argv and stage_argv[0] == "--":
        stage_argv.pop(0)
    return detached, reference_path, stage_argv


def install_exact_stage(
    *,
    native: ModuleType,
    detached: ModuleType,
    function_names: Sequence[str],
    dependency_names: Sequence[str],
    error_type: type[ErrorType],
) -> dict[str, Any]:
    """Install native stage functions after checking every referenced object."""

    dependency_objects = {name: getattr(detached, name) for name in dependency_names}
    for name, value in dependency_objects.items():
        setattr(native, name, value)
    functions = {name: getattr(native, name) for name in function_names}
    observed_dependencies: set[str] = set()
    for function_name, function in functions.items():
        unwrapped = inspect.unwrap(function)
        function_globals = unwrapped.__globals__
        referenced_names = set(unwrapped.__code__.co_names)
        for name, expected in dependency_objects.items():
            if name not in referenced_names:
                continue
            observed_dependencies.add(name)
            if function_globals.get(name) is not expected:
                raise error_type(
                    f"whole-stage dependency mismatch: {function_name}:{name}"
                )
        for name, expected in functions.items():
            if name in referenced_names and function_globals.get(name) is not expected:
                raise error_type(
                    f"whole-stage internal call mismatch: {function_name}:{name}"
                )
        setattr(detached, function_name, function)
        if getattr(detached, function_name) is not function:
            raise error_type(f"whole-stage function mismatch: {function_name}")
    missing = set(dependency_objects) - observed_dependencies
    if missing:
        raise error_type(f"unobserved whole-stage dependencies: {sorted(missing)}")
    return functions


def run_stage(
    main: Callable[[], None], script: Path, arguments: Sequence[str],
) -> int:
    """Forward argv to a stage that uses the reference script's argument parser."""

    previous = sys.argv
    try:
        sys.argv = [str(script), *arguments]
        print(f"[EMMA] {script.stem}", flush=True)
        main()
    finally:
        sys.argv = previous
    return 0
