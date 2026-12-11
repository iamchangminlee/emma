"""Fail-closed hashing and immutable JSON helpers for active EMMS code."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


class IntegrityError(RuntimeError):
    """Raised when an authenticated file or document is unsafe."""


def verified_document(path: Path, digest_field: str) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise IntegrityError(f"unsafe authenticated document: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise IntegrityError(f"invalid authenticated document: {path}") from error
    if not isinstance(document, dict):
        raise IntegrityError(f"authenticated document must be an object: {path}")
    claimed = document.get(digest_field)
    payload = dict(document)
    payload.pop(digest_field, None)
    if claimed != fingerprint(payload):
        raise IntegrityError(f"document digest mismatch: {path}")
    return document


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


def fingerprint(value: Any) -> str:
    """Return the SHA-256 of the canonical JSON representation."""

    return sha256_json(value)


def write_exclusive(path: Path, payload: bytes) -> None:
    """Publish a complete read-only file without overwriting concurrent runs."""
    from tempfile import NamedTemporaryFile

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fchmod(stream.fileno(), 0o444)
            os.fsync(stream.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
