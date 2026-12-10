"""Fail-closed hashing and immutable JSON helpers for active EMMS code."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

from emma.runtime.profile import fingerprint


class IntegrityError(RuntimeError):
    """Raised when an authenticated file or document is unsafe."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


__all__ = [
    "IntegrityError",
    "combined_ast_sha256",
    "publish_receipt",
    "selected_function_ast_sha256s",
    "selected_function_asts",
    "sha256_file",
    "verified_document",
]
