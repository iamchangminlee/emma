"""Install the shared evaluation Gaussian renderer in source hair."""

from __future__ import annotations

import inspect
from types import ModuleType
from emma.evaluation import gaussian_rgb_render as native


DEPENDENCY_NAMES = (
    "os",
    "torch",
    "math",
    "GaussianRasterizationSettings",
    "GaussianRasterizer",
    "eval_sh",
)


class MapSourceHairGaussianRenderReuseError(RuntimeError):
    """Raised when the qualified Gaussian renderer cannot bind exactly."""


def install_gaussian_render(detached: ModuleType) -> None:
    original = inspect.unwrap(detached.render)
    namespace = original.__globals__
    dependencies = {name: namespace[name] for name in DEPENDENCY_NAMES}
    for name, value in dependencies.items():
        setattr(native, name, value)
    native_render = inspect.unwrap(native.render)
    referenced = set(native_render.__code__.co_names)
    for name, value in dependencies.items():
        if name in referenced and native_render.__globals__.get(name) is not value:
            raise MapSourceHairGaussianRenderReuseError(
                f"Gaussian-render dependency mismatch: {name}"
            )
    detached.render = native.render
    if detached.render is not native.render:
        raise MapSourceHairGaussianRenderReuseError(
            "source-hair Gaussian-render identity mismatch"
        )
__all__ = [
    "DEPENDENCY_NAMES",
    "MapSourceHairGaussianRenderReuseError",
    "install_gaussian_render",
]
