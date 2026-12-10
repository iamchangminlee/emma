"""Deterministic, immutable primitives shared by EMMS contracts.

This module deliberately depends only on the Python standard library so the
control plane can be validated before any scientific runtime is installed.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterator, Mapping
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import Any


class ContractValidationError(ValueError):
    """Raised when a serialized EMMS contract is not valid."""


_IDENTIFIER_RE = re.compile(r"^[a-z][a-z0-9_.-]*$")
_SCHEMA_VERSION_RE = re.compile(r"^emms\.[a-z][a-z0-9_.-]*\.v[1-9][0-9]*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_WINDOWS_ABSOLUTE_RE = re.compile(r"^[A-Za-z]:[\\/]")


def validate_identifier(value: str, *, field: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER_RE.fullmatch(value):
        raise ContractValidationError(
            f"{field} must match {_IDENTIFIER_RE.pattern!r}; got {value!r}"
        )
    return value


def validate_schema_version(value: str, *, field: str = "schema_version") -> str:
    if not isinstance(value, str) or not _SCHEMA_VERSION_RE.fullmatch(value):
        raise ContractValidationError(
            f"{field} must be a versioned EMMS schema identifier; got {value!r}"
        )
    return value


def validate_sha256(value: str, *, field: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ContractValidationError(f"{field} must be a lowercase SHA-256 digest")
    return value


def validate_relative_path(value: str, *, field: str) -> str:
    """Validate a portable, bundle-relative POSIX path."""

    if not isinstance(value, str) or not value:
        raise ContractValidationError(f"{field} must be a non-empty relative path")
    if value.startswith(("/", "\\")) or _WINDOWS_ABSOLUTE_RE.match(value):
        raise ContractValidationError(f"{field} must not be absolute: {value!r}")
    path = PurePosixPath(value.replace("\\", "/"))
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ContractValidationError(f"{field} contains an unsafe segment: {value!r}")
    return path.as_posix()


def strict_object(
    value: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str] | None = None,
    context: str,
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{context} must be an object")
    optional = optional or set()
    keys = set(value)
    missing = required - keys
    unknown = keys - required - optional
    if missing:
        raise ContractValidationError(f"{context} is missing fields: {sorted(missing)}")
    if unknown:
        raise ContractValidationError(f"{context} has unknown fields: {sorted(unknown)}")
    return value


def _freeze(value: Any) -> Any:
    if isinstance(value, FrozenDict):
        return value
    if isinstance(value, Mapping):
        for key in value:
            if not isinstance(key, str):
                raise ContractValidationError("JSON object keys must be strings")
        return FrozenDict(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractValidationError("NaN and infinite values are forbidden")
        return value
    raise ContractValidationError(f"unsupported contract value type: {type(value).__name__}")


class FrozenDict(Mapping[str, Any]):
    """A recursively immutable mapping with deterministic key iteration."""

    __slots__ = ("_mapping", "_items")

    def __init__(self, value: Mapping[str, Any] | None = None) -> None:
        raw = value or {}
        items = tuple((key, _freeze(raw[key])) for key in sorted(raw))
        self._items = items
        self._mapping = MappingProxyType(dict(items))

    def __getitem__(self, key: str) -> Any:
        return self._mapping[key]

    def __iter__(self) -> Iterator[str]:
        return (key for key, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"FrozenDict({dict(self._items)!r})"


def freeze_json(value: Mapping[str, Any] | None) -> FrozenDict:
    return value if isinstance(value, FrozenDict) else FrozenDict(value)


def thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_json(item) for item in value]
    return value


def contract_payload(value: Any) -> Any:
    """Convert a contract object to a JSON-compatible deterministic payload."""

    if hasattr(value, "to_dict"):
        return contract_payload(value.to_dict())
    return thaw_json(_freeze(value))


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        contract_payload(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def fingerprint_json(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def contains_absolute_path(value: Any) -> bool:
    """Detect absolute path strings in a scientific, path-independent payload."""

    if isinstance(value, Mapping):
        return any(contains_absolute_path(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return any(contains_absolute_path(item) for item in value)
    return isinstance(value, str) and (
        value.startswith(("/", "\\")) or bool(_WINDOWS_ABSOLUTE_RE.match(value))
    )
