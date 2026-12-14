"""Check the contents of one avatar, tracked scene, portrait and parser snapshot."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

from emma.inputs.face_parser import PARSER_FILES, verify_parser
from emma.runtime.integrity import sha256_bytes, sha256_json

DETACHED_MANIFEST_NAME = "detached_bundle_manifest.json"
DETACHED_MANIFEST_KIND = "emms.detached-input-bundle"
_CHUNK_BYTES = 8 * 1024 * 1024


class InputContractError(RuntimeError):
    """A saved input is missing, unsafe or has changed."""


def _sha256_file(path: Path, *, borrowed: bool = False) -> str:
    digest = hashlib.sha256()
    descriptor = os.open(
        path,
        os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
    )
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or (not borrowed and before.st_nlink != 1):
            raise InputContractError(f"unsafe detached file: {path}")
        while chunk := os.read(descriptor, _CHUNK_BYTES):
            digest.update(chunk)
        after = os.fstat(descriptor)
        if _identity(before) != _identity(after):
            raise InputContractError(f"detached file changed while hashing: {path}")
    finally:
        os.close(descriptor)
    current = path.lstat()
    if _identity(before) != _identity(current):
        raise InputContractError(f"detached file entry changed while hashing: {path}")
    return digest.hexdigest()


def _identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_mode),
        int(value.st_nlink),
        int(value.st_size),
        int(value.st_mtime_ns),
        int(value.st_ctime_ns),
    )


def _symlink_record(path: Path, relative: str, before: os.stat_result) -> dict[str, Any]:
    target = os.readlink(path)
    payload = os.fsencode(target)
    if _identity(before) != _identity(path.lstat()):
        raise InputContractError(f"detached symlink changed while reading: {path}")
    return {
        "artifact_type": "symlink",
        "relative_path": relative,
        "sha256": sha256_bytes(payload),
        "size_bytes": len(payload),
        "symlink_target": target,
    }


def _tree_records(root: Path, *, borrowed: bool, files: tuple[Path, ...] | None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if files is not None:
        selected = {p.as_posix() for f in files for p in (f, *f.parents)}

    def visit(directory: Path, prefix: str) -> None:
        opened = directory.lstat()
        if not stat.S_ISDIR(opened.st_mode):
            raise InputContractError(f"detached tree member is not a directory: {directory}")
        try:
            entries = sorted(os.scandir(directory), key=lambda item: os.fsencode(item.name))
        except OSError as error:
            raise InputContractError(f"cannot enumerate detached tree: {directory}") from error
        for entry in entries:
            name = entry.name
            try:
                os.fsencode(name).decode("utf-8", errors="strict")
            except UnicodeDecodeError as error:
                raise InputContractError(f"non-UTF-8 detached filename: {entry.path!r}") from error
            relative = f"{prefix}/{name}" if prefix else name
            if files is not None and relative not in selected:
                continue
            path = Path(entry.path)
            before = entry.stat(follow_symlinks=False)
            if stat.S_ISLNK(before.st_mode):
                link = _symlink_record(path, relative, before)
                if Path(link["symlink_target"]).is_absolute() or not path.resolve(strict=True).is_relative_to(root):
                    raise InputContractError(f"input link escapes {root}: {path}")
                records.append(link)
            elif stat.S_ISDIR(before.st_mode):
                records.append(
                    {
                        "artifact_type": "directory",
                        "relative_path": relative,
                        "sha256": sha256_bytes(b""),
                        "size_bytes": 0,
                    }
                )
                visit(path, relative)
            elif stat.S_ISREG(before.st_mode):
                records.append(
                    {
                        "artifact_type": "regular_file",
                        "relative_path": relative,
                        "sha256": _sha256_file(path, borrowed=borrowed),
                        "size_bytes": before.st_size,
                    }
                )
            else:
                raise InputContractError(f"unsupported detached tree member: {path}")
            if _identity(before) != _identity(path.lstat()):
                raise InputContractError(f"detached tree member changed: {path}")
        if _identity(opened) != _identity(directory.lstat()):
            raise InputContractError(f"detached directory changed during traversal: {directory}")

    visit(root, "")
    return records


def describe_input(path: Path, role: str, *, borrowed: bool = False, parser_cache: bool = False) -> dict[str, Any]:
    """Allow hard links only in the user's original files, never in the saved copy."""
    artifact_type = "directory_tree" if role in {"source_scene", "face_parser_model"} else "regular_file"
    try:
        status = path.lstat()
    except OSError as error:
        raise InputContractError(f"missing detached input: {path}") from error
    if artifact_type == "regular_file" and stat.S_ISREG(status.st_mode):
        return {
            "artifact_type": "regular_file",
            "member_count": None,
            "sha256": _sha256_file(path, borrowed=borrowed),
            "size_bytes": status.st_size,
        }
    if artifact_type == "directory_tree" and stat.S_ISDIR(status.st_mode):
        files = PARSER_FILES if role == "face_parser_model" and parser_cache else None
        members = _tree_records(path, borrowed=borrowed, files=files)
        if role == "face_parser_model":
            verify_parser(path, digests={m["relative_path"]: m["sha256"] for m in members})
        return {
            "artifact_type": "directory_tree",
            "member_count": len(members),
            "sha256": sha256_json(members),
            "size_bytes": sum(int(member["size_bytes"]) for member in members),
        }
    raise InputContractError(
        f"detached input type mismatch: {path}: expected {artifact_type}"
    )


def load_manifest(path: Path, expected_sha256: str) -> dict[str, Any]:
    if path.name != DETACHED_MANIFEST_NAME or not path.is_absolute():
        raise InputContractError(f"invalid detached manifest path: {path}")
    if path.is_symlink() or not path.is_file() or _sha256_file(path) != expected_sha256:
        raise InputContractError(f"detached manifest identity mismatch: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise InputContractError(f"invalid detached manifest: {path}") from error
    if (
        not isinstance(document, dict)
        or document.get("schema_version") != 1
        or document.get("kind") != DETACHED_MANIFEST_KIND
        or document.get("input_bundle_id") != path.parent.name
    ):
        raise InputContractError(f"unexpected detached manifest: {path}")
    payload_name = document.get("payload_directory")
    identity = document.get("payload_identity_sha256")
    if payload_name != f"payload-{str(identity)[:20]}":
        raise InputContractError("detached payload directory is not content addressed")
    return document


def verify_inputs(root: Path, records: list[dict], required: dict[str, str], *, for_export=False) -> tuple[list[dict], dict]:
    """Verify saved inputs before use. Exports never open the parser."""
    if not root.is_dir() or root.resolve() != root:
        raise InputContractError(f"unsafe input directory: {root}")
    by_path = {row["logical_path"]: row for row in records}
    if len(by_path) != len(records) or set(by_path) != set(required.values()):
        raise InputContractError("unexpected or duplicate input records")
    inputs = []
    observations = []
    # Only the paths computed by case_input_paths can be read from a manifest.
    for role, key in required.items():
        path = root / key
        expected = by_path.get(key)
        if not expected or expected["logical_role"] != role or path.resolve() != path:
            raise InputContractError(f"missing or redirected {role}: {path}")
        if for_export and role == "face_parser_model":
            actual = {k: expected[k] for k in ("artifact_type", "member_count", "sha256", "size_bytes")}
        else:
            actual = describe_input(path, role)
        if any(expected.get(field) != value for field, value in actual.items()):
            raise InputContractError(f"saved {role} changed: {path}. Use a fresh --run-id.")
        observations.append(dict(logical_path=key, **actual))
        inputs.append(dict(logical_path=key, logical_role=role, path=str(path),
                           artifact_type=actual["artifact_type"], size_bytes=actual["size_bytes"], sha256=actual["sha256"]))
    observations.sort(key=lambda item: item["logical_path"])
    return inputs, {
        "checked_records": len(inputs), "errors": [], "valid": True,
        "observations": observations, "observations_sha256": sha256_json(observations),
        "requested_records": len(required),
    }
