"""Authenticate the immutable input files consumed by one EMMS case."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from emma.paths import EMMS_DATA_ROOT
from emma.runtime.integrity import fingerprint, sha256_bytes, sha256_file, sha256_json

DETACHED_MANIFEST_NAME = "detached_bundle_manifest.json"
DETACHED_MANIFEST_KIND = "emms.detached-input-bundle"
_CHUNK_BYTES = 8 * 1024 * 1024


class InputContractError(RuntimeError):
    """Raised when a detached scientific input is missing or has changed."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    descriptor = os.open(
        path,
        os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
    )
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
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


def _logical_parts(value: object) -> tuple[str, ...]:
    if not isinstance(value, str) or not value:
        raise InputContractError("logical path must be a nonempty string")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise InputContractError(f"unsafe logical path: {value!r}")
    if path.as_posix() != value:
        raise InputContractError(f"logical path is not canonical: {value!r}")
    return path.parts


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


def _tree_records(root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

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
            path = Path(entry.path)
            before = entry.stat(follow_symlinks=False)
            if stat.S_ISLNK(before.st_mode):
                records.append(_symlink_record(path, relative, before))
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
                        "sha256": _sha256_file(path),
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


def _observe(path: Path, record: Mapping[str, Any]) -> dict[str, Any]:
    try:
        status = path.lstat()
    except OSError as error:
        raise InputContractError(f"missing detached input: {path}") from error
    artifact_type = record.get("artifact_type")
    if artifact_type == "regular_file" and stat.S_ISREG(status.st_mode):
        return {
            "artifact_type": "regular_file",
            "member_count": None,
            "sha256": _sha256_file(path),
            "size_bytes": status.st_size,
        }
    if artifact_type == "symlink" and stat.S_ISLNK(status.st_mode):
        observed = _symlink_record(path, "", status)
        return {
            "artifact_type": "symlink",
            "member_count": None,
            "sha256": observed["sha256"],
            "size_bytes": observed["size_bytes"],
            "symlink_target": observed["symlink_target"],
        }
    if artifact_type == "directory_tree" and stat.S_ISDIR(status.st_mode):
        members = _tree_records(path)
        return {
            "artifact_type": "directory_tree",
            "member_count": len(members),
            "sha256": sha256_json(members),
            "size_bytes": sum(int(member["size_bytes"]) for member in members),
        }
    raise InputContractError(
        f"detached input type mismatch: {path}: expected {artifact_type}"
    )


def describe_detached_artifact(path: str | Path, artifact_type: str) -> dict[str, Any]:
    """Return the canonical identity record for one candidate bundle artifact."""

    if artifact_type not in {"regular_file", "directory_tree"}:
        raise InputContractError(f"unsupported bundle artifact type: {artifact_type}")
    return _observe(Path(path), {"artifact_type": artifact_type})


def _load_manifest(path: Path, expected_sha256: str) -> dict[str, Any]:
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


def verify_detached_records(
    manifest_path: str | Path,
    logical_paths: list[str] | tuple[str, ...],
    *,
    expected_manifest_sha256: str,
) -> dict[str, Any]:
    """Hash and verify only the immutable records used by one case."""

    path = Path(manifest_path)
    if len(expected_manifest_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in expected_manifest_sha256
    ):
        raise InputContractError("expected manifest digest must be lowercase SHA-256")
    requested = tuple(logical_paths)
    if not requested or len(requested) != len(set(requested)):
        raise InputContractError("detached record selection must be nonempty and unique")
    for logical_path in requested:
        _logical_parts(logical_path)

    document = _load_manifest(path, expected_manifest_sha256)
    records = document.get("records")
    if not isinstance(records, list):
        raise InputContractError("detached records must be an array")
    records_by_path = {
        record.get("logical_path"): record
        for record in records
        if isinstance(record, Mapping)
    }
    payload_root = path.parent / str(document["payload_directory"])
    if payload_root.is_symlink() or not payload_root.is_dir():
        raise InputContractError(f"unsafe detached payload root: {payload_root}")

    errors: list[str] = []
    observations: list[dict[str, Any]] = []
    for logical_path in requested:
        record = records_by_path.get(logical_path)
        if not isinstance(record, Mapping):
            errors.append(f"requested detached record is missing: {logical_path}")
            continue
        try:
            observation = _observe(payload_root.joinpath(*_logical_parts(logical_path)), record)
            for key in (
                "artifact_type",
                "size_bytes",
                "sha256",
                "member_count",
                "symlink_target",
            ):
                if key in record and observation.get(key) != record.get(key):
                    raise InputContractError(
                        f"{key}={observation.get(key)!r} != {record.get(key)!r}"
                    )
            observations.append({"logical_path": logical_path, **observation})
        except InputContractError as error:
            errors.append(f"record {logical_path}: {error}")

    observations.sort(key=lambda item: item["logical_path"])
    return {
        "checked_records": len(observations),
        "errors": errors,
        "observations": observations,
        "observations_sha256": sha256_json(observations),
        "provenance_source_uris_opened": 0,
        "requested_records": len(requested),
        "valid": not errors and len(observations) == len(requested),
    }


SUPPLEMENT_ROOT = EMMS_DATA_ROOT / "inputs" / "optimization-supplements-v1"


class OptimizationSupplementError(RuntimeError):
    """Raised when an optimizer supplement is missing or unsafe."""


def _case_parts(case_key: str) -> tuple[str, str, str]:
    parts = tuple(case_key.split("/"))
    if len(parts) != 3 or any(not part or part in {".", ".."} for part in parts):
        raise OptimizationSupplementError(f"invalid case key: {case_key!r}")
    return parts


def _safe_name(name: str) -> str:
    path = PurePosixPath(name)
    if path.is_absolute() or len(path.parts) != 1 or path.name in {"", ".", ".."}:
        raise OptimizationSupplementError(f"invalid artifact name: {name!r}")
    return path.name


def load_optimizer_supplement(*, case_key: str, name: str) -> Path:
    identity, style, variant = _case_parts(case_key)
    filename = _safe_name(name)
    manifest = SUPPLEMENT_ROOT / identity / style / variant / "supplement_manifest.json"
    if not manifest.is_file() or manifest.is_symlink():
        raise OptimizationSupplementError(f"missing optimizer supplement: {manifest}")
    document = json.loads(manifest.read_text(encoding="utf-8"))
    claimed = document.pop("manifest_payload_sha256", None)
    if claimed != fingerprint(document):
        raise OptimizationSupplementError("optimizer supplement manifest mismatch")
    artifact = document.get("artifact", {})
    path = Path(str(artifact.get("path", "")))
    expected = str(artifact.get("sha256", ""))
    if artifact.get("name") != filename or not path.is_file() or path.is_symlink():
        raise OptimizationSupplementError("optimizer supplement artifact mismatch")
    if not str(path).startswith(str(SUPPLEMENT_ROOT) + "/"):
        raise OptimizationSupplementError("optimizer supplement escapes detached root")
    if path.stat().st_size != artifact.get("size_bytes") or sha256_file(path) != expected:
        raise OptimizationSupplementError("optimizer supplement identity mismatch")
    return path
