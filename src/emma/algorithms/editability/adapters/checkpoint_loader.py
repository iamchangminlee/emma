"""Install the shared checkpoint loader in the source-hair stage."""

from __future__ import annotations

import inspect
from types import ModuleType
from emma.algorithms.morphing.optimizer.rig import checkpoint as native


FUNCTION_NAMES = ("ensure_gaussian_trainable_tensors", "load_checkpoint")
CONSUMER_SYMBOLS = ("load_checkpoint",)


class MapSourceHairCheckpointReuseError(RuntimeError):
    """Raised when the qualified checkpoint loader cannot bind exactly."""


def install_checkpoint_loader(detached: ModuleType) -> None:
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
__all__ = [
    "CONSUMER_SYMBOLS",
    "FUNCTION_NAMES",
    "MapSourceHairCheckpointReuseError",
    "install_checkpoint_loader",
]
