"""Install shared target-hair helpers in the source-hair stage."""

from __future__ import annotations

import inspect
from types import ModuleType
from emma.algorithms.editability.target import hair as native


FUNCTION_NAMES = (
    "fit_max_side",
    "largest_connected_component",
    "project_vertices",
    "rasterize_face_ids",
    "resolve_parser_model",
)
CONSUMER_SYMBOLS = (
    "fit_max_side",
    "largest_connected_component",
    "rasterize_face_ids",
    "resolve_parser_model",
)
DEPENDENCY_NAMES = ("Path", "np", "torch", "Image", "EMS4D_ROOT")


class MapSourceHairTargetHelperReuseError(RuntimeError):
    """Raised when qualified target helpers cannot bind to source hair."""


def install_target_helpers(detached: ModuleType) -> None:
    originals = {name: getattr(detached, name) for name in CONSUMER_SYMBOLS}
    namespaces = {id(inspect.unwrap(value).__globals__) for value in originals.values()}
    if len(namespaces) != 1:
        raise MapSourceHairTargetHelperReuseError(
            "source-hair target helpers do not share one namespace"
        )
    namespace = inspect.unwrap(originals["rasterize_face_ids"]).__globals__
    dependencies = {name: namespace[name] for name in DEPENDENCY_NAMES}
    for name, value in dependencies.items():
        setattr(native, name, value)
    functions = {name: getattr(native, name) for name in FUNCTION_NAMES}
    for function_name, function in functions.items():
        function_globals = inspect.unwrap(function).__globals__
        referenced = set(inspect.unwrap(function).__code__.co_names)
        for name, value in dependencies.items():
            if name in referenced and function_globals.get(name) is not value:
                raise MapSourceHairTargetHelperReuseError(
                    f"target-helper dependency mismatch: {function_name}:{name}"
                )
    if (
        inspect.unwrap(functions["rasterize_face_ids"]).__globals__.get(
            "project_vertices"
        )
        is not functions["project_vertices"]
    ):
        raise MapSourceHairTargetHelperReuseError(
            "target-helper rasterizer projection mismatch"
        )
    for name in CONSUMER_SYMBOLS:
        setattr(detached, name, functions[name])
        if getattr(detached, name) is not functions[name]:
            raise MapSourceHairTargetHelperReuseError(
                f"source-hair target-helper identity mismatch: {name}"
            )
__all__ = [
    "CONSUMER_SYMBOLS",
    "FUNCTION_NAMES",
    "MapSourceHairTargetHelperReuseError",
    "install_target_helpers",
]
