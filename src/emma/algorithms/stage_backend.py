"""Shared dependency-identity installation for exact whole-stage ports."""

from __future__ import annotations

import inspect
from types import ModuleType
from typing import Any, Mapping, Sequence, TypeVar


ErrorType = TypeVar("ErrorType", bound=RuntimeError)


def install_exact_stage(
    *,
    native: ModuleType,
    detached: ModuleType,
    function_names: Sequence[str],
    dependency_objects: Mapping[str, Any],
    error_type: type[ErrorType],
) -> dict[str, Any]:
    """Install native stage functions after checking every referenced object."""

    ordered_functions = tuple(function_names)
    for name, value in dependency_objects.items():
        setattr(native, name, value)
    functions = {name: getattr(native, name) for name in ordered_functions}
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


__all__ = ["install_exact_stage"]
