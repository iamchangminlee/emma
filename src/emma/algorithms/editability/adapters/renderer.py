"""Share GaussianAvatar model and rendering code with the map stages."""

from __future__ import annotations

import inspect
from types import ModuleType

from emma.rendering import model as model_loader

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
    from emma.rendering import gaussian_rgb_render as native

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


FUNCTION_NAMES = ("ensure_gaussian_trainable_tensors", "load_checkpoint")
CONSUMER_SYMBOLS = ("load_checkpoint",)


class MapSourceHairCheckpointReuseError(RuntimeError):
    """Raised when the qualified checkpoint loader cannot bind exactly."""


def install_checkpoint_loader(detached: ModuleType) -> None:
    from emma.algorithms.morphing.optimizer.rig import checkpoint as native

    original = inspect.unwrap(detached.load_checkpoint)
    native_load = inspect.unwrap(native.load_checkpoint)
    if original.__code__.co_names != native_load.__code__.co_names:
        raise MapSourceHairCheckpointReuseError(
            "source-hair checkpoint dependency names changed"
        )
    native.torch = original.__globals__["torch"]
    if native_load.__globals__.get("torch") is not original.__globals__["torch"]:
        raise MapSourceHairCheckpointReuseError(
            "checkpoint Torch dependency identity mismatch"
        )
    if (
        native_load.__globals__.get("ensure_gaussian_trainable_tensors")
        is not native.ensure_gaussian_trainable_tensors
    ):
        raise MapSourceHairCheckpointReuseError(
            "checkpoint trainability helper identity mismatch"
        )
    detached.load_checkpoint = native.load_checkpoint
    if detached.load_checkpoint is not native.load_checkpoint:
        raise MapSourceHairCheckpointReuseError(
            "source-hair checkpoint function identity mismatch"
        )


PRODUCTION_NAMES = ("ModelParams", "OptimizationParams")


class MapSourceHairArgumentSchemaReuseError(RuntimeError):
    """Raised when qualified argument schemas cannot bind exactly."""


def install_argument_schemas(detached: ModuleType) -> None:
    from emma.rendering import model as native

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
