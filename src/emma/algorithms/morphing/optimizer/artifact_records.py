"""Shared fail-closed provenance helpers for RouteCore artifact records."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from emma.optimization.process import sha256
from emma.runtime.profile import fingerprint


class RouteCoreArtifactError(RuntimeError):
    """Raised when RouteCore provenance cannot be validated and sealed."""


_HASH_CACHE: dict[tuple[str, int, int, int, int, int], str] = {}


def _stat_key(path: Path) -> tuple[str, int, int, int, int, int]:
    resolved = path.resolve()
    stat = resolved.stat()
    return (
        str(resolved),
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )


def _cached_sha256(path: Path) -> str:
    key = _stat_key(path)
    digest = _HASH_CACHE.get(key)
    if digest is None:
        digest = sha256(path)
        if _stat_key(path) != key:
            raise RouteCoreArtifactError(f"file changed while hashing: {path}")
        _HASH_CACHE[key] = digest
    return digest


def _function_ast_sha256(path: Path, symbol: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    matches = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == symbol
    ]
    if len(matches) != 1:
        raise RouteCoreArtifactError(
            f"expected one top-level function {symbol!r} in {path}"
        )
    payload = ast.dump(matches[0], include_attributes=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _function_closure_ast_sha256(path: Path, symbols: list[str]) -> str:
    payload = "\n".join(
        ast.dump(
            next(
                node
                for node in ast.parse(
                    path.read_text(encoding="utf-8"), filename=str(path)
                ).body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == symbol
            ),
            include_attributes=False,
        )
        for symbol in symbols
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _checkpoint_count(path: Path) -> int:
    try:
        payload = torch.load(
            path,
            map_location="cpu",
            mmap=True,
            weights_only=False,
        )
    except TypeError:
        payload = torch.load(path, map_location="cpu", mmap=True)
    except RuntimeError:
        try:
            payload = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            payload = torch.load(path, map_location="cpu")
    capture = payload[0] if isinstance(payload, tuple) and len(payload) == 2 else payload
    if not isinstance(capture, (tuple, list)) or len(capture) < 2:
        raise RouteCoreArtifactError(f"unsupported checkpoint payload: {path}")
    xyz = capture[1]
    if not hasattr(xyz, "shape") or tuple(xyz.shape[1:]) != (3,):
        raise RouteCoreArtifactError(f"checkpoint has no captured XYZ: {path}")
    return int(xyz.shape[0])


def _array_record(path: Path, *, expected_count: int) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise RouteCoreArtifactError(f"missing or unsafe array: {path}")
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.ndim < 1 or int(values.shape[0]) != expected_count:
        raise RouteCoreArtifactError(
            f"array cardinality mismatch: {path}: {values.shape} != {expected_count}"
        )
    return {
        "path": str(path.resolve()),
        "shape": [int(value) for value in values.shape],
        "sha256": _cached_sha256(path),
    }


def _file_record(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise RouteCoreArtifactError(f"missing or unsafe file: {path}")
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": _cached_sha256(path),
    }


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _write_exclusive(path: Path, document: dict[str, Any]) -> None:
    payload = dict(document)
    payload["manifest_payload_sha256"] = fingerprint(payload)
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
        0o444,
    )
    try:
        view = memoryview(encoded)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise RouteCoreArtifactError(f"short recipe write: {path}")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = [
    "RouteCoreArtifactError",
    "_array_record",
    "_cached_sha256",
    "_checkpoint_count",
    "_file_record",
    "_function_ast_sha256",
    "_function_closure_ast_sha256",
    "_json_value",
    "_write_exclusive",
]
