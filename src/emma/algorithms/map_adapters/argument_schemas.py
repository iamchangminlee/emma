"""Install the shared evaluation argument schemas in source hair."""

from __future__ import annotations

from types import ModuleType
from emma.evaluation import argument_schemas as native


PRODUCTION_NAMES = ("ModelParams", "OptimizationParams")


class MapSourceHairArgumentSchemaReuseError(RuntimeError):
    """Raised when qualified argument schemas cannot bind exactly."""


def install_argument_schemas(detached: ModuleType) -> None:
    for name in PRODUCTION_NAMES:
        schema = getattr(native, name)
        setattr(detached, name, schema)
        if getattr(detached, name) is not schema:
            raise MapSourceHairArgumentSchemaReuseError(
                f"source-hair argument-schema identity mismatch: {name}"
            )
    if detached.ModelParams.__mro__[1] is not native.ParamGroup:
        raise MapSourceHairArgumentSchemaReuseError("ModelParams base mismatch")
    if detached.OptimizationParams.__mro__[1] is not native.ParamGroup:
        raise MapSourceHairArgumentSchemaReuseError(
            "OptimizationParams base mismatch"
        )
__all__ = [
    "MapSourceHairArgumentSchemaReuseError",
    "PRODUCTION_NAMES",
    "install_argument_schemas",
]
