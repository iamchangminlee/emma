"""Canonical serialization and hashing primitives."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


_READ_CHUNK_SIZE = 8 * 1024 * 1024


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize JSON-compatible data deterministically.

    NaN and infinity are rejected because different JSON implementations encode
    them differently and they are unsuitable for content-addressed identifiers.
    """

    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(_READ_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def content_id(prefix: str, payload: Mapping[str, Any], length: int = 20) -> str:
    """Create a readable, content-addressed identifier."""

    if not prefix or any(character.isspace() for character in prefix):
        raise ValueError("identifier prefix must be non-empty and contain no spaces")
    if length < 12 or length > 64:
        raise ValueError("identifier digest length must be between 12 and 64")
    return f"{prefix}-{sha256_json(dict(payload))[:length]}"
