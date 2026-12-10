"""Install the shared evaluation model loader in map stages."""

from __future__ import annotations

from types import ModuleType
from emma.evaluation import model_loader


class MapTargetHairModelLoaderReuseError(RuntimeError):
    """Raised when the shared model loader cannot be installed exactly."""


def install_model_loader(detached: ModuleType) -> None:
    original = detached.load_gaussian_model
    namespace = original.__globals__
    model_loader.Scene = namespace["Scene"]
    model_loader.FlameGaussianModel = namespace["FlameGaussianModel"]
    detached.load_gaussian_model = model_loader.load_gaussian_model
    if detached.load_gaussian_model is not model_loader.load_gaussian_model:
        raise MapTargetHairModelLoaderReuseError(
            "target-hair model-loader identity mismatch"
        )
__all__ = [
    "MapTargetHairModelLoaderReuseError",
    "install_model_loader",
]
