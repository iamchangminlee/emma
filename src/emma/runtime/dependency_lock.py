"""Resolve and verify the pinned scientific dependency runtime.

Production modules should depend on this typed boundary rather than knowing a
content-addressed staging directory name.  The lock records dependency
identity; it does not copy or reimplement GaussianAvatar-Editor, VHAP, or CUDA
extensions.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from emma.paths import captured_path
from emma.paths import EMMS_DEPENDENCY_SOURCE_ROOT, EMMS_RUNTIME_ROOT, EMMS_SOURCE_ROOT
from emma.runtime.profile import fingerprint


LOCK_PATH = EMMS_SOURCE_ROOT / "environment" / "scientific-runtime-lock.json"


class DependencyLockError(RuntimeError):
    """Raised when the pinned scientific dependency closure is ambiguous."""


@dataclass(frozen=True)
class ScientificDependencies:
    scientific_runtime: Path
    gaussian_avatar_editor: Path
    vhap: Path
    analysis_runtime: Path
    tree_sha256: str
    assembly_receipt: Path
    assembly_receipt_sha256: str
    assembly_payload_sha256: str
    analysis_entrypoint: Path
    analysis_entrypoint_sha256: str
    required_entrypoints: Mapping[str, str]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _safe_relative(value: object) -> bool:
    if not isinstance(value, str) or not value:
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and ".." not in path.parts and "." not in path.parts


def _require_fields(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise DependencyLockError(
            f"{label} fields changed: expected={sorted(expected)} observed={sorted(value)}"
        )


def _load_lock() -> dict[str, Any]:
    if not LOCK_PATH.is_file() or LOCK_PATH.is_symlink():
        raise DependencyLockError(f"missing or unsafe dependency lock: {LOCK_PATH}")
    try:
        document = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DependencyLockError(f"cannot read dependency lock: {LOCK_PATH}") from error
    if not isinstance(document, dict):
        raise DependencyLockError("dependency lock must be a JSON object")
    _require_fields(
        document,
        {
            "schema_version",
            "kind",
            "qualification",
            "runtime_directory",
            "tree_sha256",
            "assembly_receipt",
            "analysis_runtime",
            "component_trees",
            "required_entrypoints",
            "network_fallback",
            "lock_sha256",
        },
        "dependency lock",
    )
    claimed = document.pop("lock_sha256", None)
    if claimed != fingerprint(document):
        raise DependencyLockError("dependency lock self digest mismatch")
    document["lock_sha256"] = claimed
    if document.get("schema_version") != 1 or document.get("kind") != (
        "emms.scientific-runtime-lock"
    ):
        raise DependencyLockError("unexpected dependency lock schema")
    if document.get("network_fallback") is not False:
        raise DependencyLockError("scientific dependency network fallback must be false")
    qualification = document.get("qualification")
    if not isinstance(qualification, Mapping) or qualification.get("status") != "qualified":
        raise DependencyLockError("scientific dependency lock is not qualified")
    tree_sha256 = document.get("tree_sha256")
    if not _is_sha256(tree_sha256):
        raise DependencyLockError("invalid scientific runtime tree digest")
    component_trees = document.get("component_trees")
    if not isinstance(component_trees, Mapping) or set(component_trees) != {
        "gaussian_avatar_editor",
        "vhap",
    } or not all(_is_sha256(value) for value in component_trees.values()):
        raise DependencyLockError("invalid scientific component tree identities")
    runtime_directory = document.get("runtime_directory")
    if not _safe_relative(runtime_directory) or not str(runtime_directory).endswith(
        str(tree_sha256)[:20]
    ):
        raise DependencyLockError("runtime directory is not bound to its tree digest")
    required = document.get("required_entrypoints")
    if not isinstance(required, Mapping) or not required:
        raise DependencyLockError("required dependency entrypoints are missing")
    for relative, digest in required.items():
        if not _safe_relative(relative) or not _is_sha256(digest):
            raise DependencyLockError(f"invalid dependency entrypoint: {relative!r}")
    return document


def resolve_scientific_dependencies() -> ScientificDependencies:
    """Resolve paths from the checked-in lock without touching dependency files."""

    document = _load_lock()
    assembly = document["assembly_receipt"]
    analysis = document["analysis_runtime"]
    if not isinstance(assembly, Mapping) or not isinstance(analysis, Mapping):
        raise DependencyLockError("dependency receipt bindings must be objects")
    _require_fields(
        assembly,
        {"relative_path", "file_sha256", "payload_sha256"},
        "assembly receipt",
    )
    _require_fields(analysis, {"directory", "entrypoint", "sha256"}, "analysis runtime")
    if not _safe_relative(assembly["relative_path"]) or not all(
        _is_sha256(assembly[key]) for key in ("file_sha256", "payload_sha256")
    ):
        raise DependencyLockError("invalid assembly receipt binding")
    if not _safe_relative(analysis["directory"]) or not _safe_relative(
        analysis["entrypoint"]
    ) or not _is_sha256(analysis["sha256"]):
        raise DependencyLockError("invalid analysis runtime binding")
    scientific_runtime = EMMS_DEPENDENCY_SOURCE_ROOT / document["runtime_directory"]
    return ScientificDependencies(
        scientific_runtime=scientific_runtime,
        gaussian_avatar_editor=scientific_runtime / "third_party" / "GaussianAvatar-Editor",
        vhap=scientific_runtime / "third_party" / "VHAP",
        analysis_runtime=EMMS_DEPENDENCY_SOURCE_ROOT / analysis["directory"],
        tree_sha256=document["tree_sha256"],
        assembly_receipt=EMMS_RUNTIME_ROOT / assembly["relative_path"],
        assembly_receipt_sha256=assembly["file_sha256"],
        assembly_payload_sha256=assembly["payload_sha256"],
        analysis_entrypoint=(
            EMMS_DEPENDENCY_SOURCE_ROOT
            / analysis["directory"]
            / analysis["entrypoint"]
        ),
        analysis_entrypoint_sha256=analysis["sha256"],
        required_entrypoints=dict(document["required_entrypoints"]),
    )


def verify_scientific_dependencies(
    dependencies: ScientificDependencies | None = None,
) -> ScientificDependencies:
    """Verify the receipt and active entrypoints without rehashing the 92 MB tree."""

    resolved = dependencies or resolve_scientific_dependencies()
    root = resolved.scientific_runtime
    if not root.is_dir() or root.is_symlink():
        raise DependencyLockError(f"missing or unsafe scientific runtime: {root}")
    receipt = resolved.assembly_receipt
    if not receipt.is_file() or receipt.is_symlink() or _sha256(receipt) != (
        resolved.assembly_receipt_sha256
    ):
        raise DependencyLockError(f"assembly receipt identity mismatch: {receipt}")
    try:
        assembly = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DependencyLockError(f"cannot read assembly receipt: {receipt}") from error
    claimed = assembly.pop("receipt_sha256", None)
    if claimed != resolved.assembly_payload_sha256 or claimed != fingerprint(assembly):
        raise DependencyLockError("assembly receipt self digest mismatch")
    tree = assembly.get("tree")
    if not isinstance(tree, Mapping) or tree.get("tree_sha256") != resolved.tree_sha256:
        raise DependencyLockError("assembled scientific runtime tree identity mismatch")
    if captured_path(assembly["destination"]) != root:
        raise DependencyLockError("assembly receipt destination mismatch")
    for relative, expected in resolved.required_entrypoints.items():
        path = root / relative
        if not path.is_file() or path.is_symlink() or _sha256(path) != expected:
            raise DependencyLockError(f"dependency entrypoint identity mismatch: {path}")
    if (
        not resolved.analysis_runtime.is_dir()
        or resolved.analysis_runtime.is_symlink()
        or not resolved.analysis_entrypoint.is_file()
        or resolved.analysis_entrypoint.is_symlink()
        or _sha256(resolved.analysis_entrypoint)
        != resolved.analysis_entrypoint_sha256
    ):
        raise DependencyLockError(
            "GA analysis compatibility identity mismatch: "
            f"{resolved.analysis_entrypoint}"
        )
    return resolved


__all__ = [
    "DependencyLockError",
    "ScientificDependencies",
    "resolve_scientific_dependencies",
    "verify_scientific_dependencies",
]
