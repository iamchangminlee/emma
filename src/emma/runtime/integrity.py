"""Fail-closed hashing and immutable JSON helpers for active EMMS code."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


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


def publish_receipt(path: Path, payload: Mapping[str, Any]) -> Path:
    document = dict(payload)
    checks = document.get("checks")
    if not isinstance(checks, dict) or not all(checks.values()):
        raise IntegrityError(f"refusing failed receipt: {checks}")
    document["receipt_payload_sha256"] = fingerprint(document)
    encoded = (
        json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
        0o400,
    )
    try:
        view = memoryview(encoded)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise IntegrityError("short receipt write")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return path


def selected_function_asts(path: Path, names: Iterable[str]) -> dict[str, str]:
    ordered = tuple(names)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in ordered
    }
    missing = [name for name in ordered if name not in nodes]
    if missing:
        raise IntegrityError(f"selected functions are missing from {path}: {missing}")
    return {
        name: ast.dump(nodes[name], include_attributes=False) for name in ordered
    }


def selected_function_ast_sha256s(
    path: Path,
    names: Iterable[str],
) -> dict[str, str]:
    return {
        name: hashlib.sha256(value.encode("utf-8")).hexdigest()
        for name, value in selected_function_asts(path, names).items()
    }


def combined_ast_sha256(path: Path, names: Iterable[str]) -> str:
    values = selected_function_asts(path, names).values()
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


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


def fingerprint(value: Any) -> str:
    """Return the SHA-256 of the canonical JSON representation."""

    return sha256_json(value)
