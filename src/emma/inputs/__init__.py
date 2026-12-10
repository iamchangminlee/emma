"""Immutable scientific inputs consumed by EMMS."""

from .detached import (
    InputContractError,
    describe_detached_artifact,
    verify_detached_records,
)

__all__ = [
    "InputContractError",
    "describe_detached_artifact",
    "verify_detached_records",
]
