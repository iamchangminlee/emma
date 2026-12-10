"""Shared authentication for physically captured scientific environments.

GA preprocessing, VHAP, and FLUX2 intentionally use different package stacks.
They remain separate immutable environments; only their identical lock-file
validation is shared here.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from emma.paths import EMMA_RESOURCE_ROOT, EMMS_ENV_ROOT, EMMS_SOURCE_ROOT
from emma.runtime.integrity import fingerprint


class CapturedEnvironmentError(RuntimeError):
    """Raised when an offline environment is absent or no longer authentic."""


@dataclass(frozen=True)
class CapturedEnvironment:
    """Authenticated interpreter and package identity for one runtime profile."""

    root: Path
    python: Path
    manifest_sha256: str
    packages: dict[str, str]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _installed_profile(root: Path, executable_hash: str) -> str | None:
    """Conda rewrites the Python binary prefix. Verify the upstream and relocated identities."""
    for name in ("ga", "vhap", "flux"):
        path = EMMS_SOURCE_ROOT / "environment/linux" / f"{name}.json"
        spec = json.loads(path.read_text())
        if spec["directory"] != root.name:
            continue
        lock_hash = _sha256(path)
        stamp = EMMA_RESOURCE_ROOT / ".emma-install" / (name + ".done")
        if not stamp.is_file() or stamp.read_text() != lock_hash:
            return None
        pin = spec["interpreter"]
        record = json.loads((root / "conda-meta" / pin["record"]).read_text())
        if record.get("sha256") != pin["package_sha256"]:
            return None
        for item in record["paths_data"]["paths"]:
            if (item["_path"] == "bin/python3.10" and item["sha256"] == pin["file_sha256"]
                    and item.get("sha256_in_prefix") == executable_hash):
                return lock_hash
    return None


def verify_captured_environment(
    lock_path: Path,
    *,
    expected_kind: str,
    label: str,
    deep: bool = False,
) -> CapturedEnvironment:
    """Authenticate one content-addressed, EMMS-owned environment."""

    if not lock_path.is_file() or lock_path.is_symlink():
        raise CapturedEnvironmentError(f"missing {label} lock: {lock_path}")
    try:
        document: dict[str, Any] = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CapturedEnvironmentError(f"invalid {label} lock: {lock_path}") from error
    claimed = document.pop("lock_payload_sha256", None)
    if claimed != fingerprint(document):
        raise CapturedEnvironmentError(f"{label} lock fingerprint mismatch")
    if (
        document.get("schema_version") != 1
        or document.get("kind") != expected_kind
        or document.get("status") != "captured-offline"
        or document.get("network_fallback") is not False
    ):
        raise CapturedEnvironmentError(f"unexpected {label} lock contract")

    root = EMMS_ENV_ROOT / str(document["runtime_directory"])
    if not root.is_dir() or root.is_symlink():
        raise CapturedEnvironmentError(f"missing or unsafe {label}: {root}")
    python = root / "bin" / "python"
    try:
        resolved_python = python.resolve(strict=True)
        resolved_python.relative_to(root)
    except (OSError, ValueError) as error:
        raise CapturedEnvironmentError(f"unsafe {label} Python: {python}") from error
    interpreter_hash = _sha256(resolved_python)
    profile_hash = document["manifest_sha256"]
    if interpreter_hash != document["python_sha256"]:
        try:
            profile_hash = _installed_profile(root, interpreter_hash)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise CapturedEnvironmentError(f"invalid public profile receipt for {label}") from error
        if profile_hash is None:
            raise CapturedEnvironmentError(f"{label} Python identity mismatch")
        if deep:
            raise CapturedEnvironmentError("deep historical prefix comparison requires the original captured environment")

    if deep:
        observed = _prefix_manifest(root)
        expected = {
            "counts": document["counts"],
            "regular_bytes": document["regular_bytes"],
            "manifest_sha256": document["manifest_sha256"],
            "python_sha256": document["python_sha256"],
        }
        current = {key: observed[key] for key in expected}
        if current != expected:
            raise CapturedEnvironmentError(f"{label} tree changed: {current}")

    packages = document.get("packages")
    if not isinstance(packages, dict) or not packages:
        raise CapturedEnvironmentError(f"{label} package inventory is missing")
    return CapturedEnvironment(
        root=root,
        python=python,
        manifest_sha256=str(profile_hash),
        packages={str(key): str(value) for key, value in packages.items()},
    )


def _prefix_manifest(prefix: Path) -> dict[str, Any]:
    if not prefix.is_dir() or prefix.is_symlink():
        raise CapturedEnvironmentError(f"candidate prefix is unsafe: {prefix}")
    digest = hashlib.sha256()
    counts = {"directory": 0, "regular": 0, "symlink": 0}
    regular_bytes = 0
    for path in sorted(prefix.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(prefix).as_posix()
        metadata = path.lstat()
        if stat.S_ISDIR(metadata.st_mode):
            record: Sequence[Any] = (
                relative,
                "directory",
                metadata.st_mode & 0o7777,
                0,
                None,
            )
            counts["directory"] += 1
        elif stat.S_ISREG(metadata.st_mode):
            file_sha = _sha256(path)
            record = (
                relative,
                "regular",
                metadata.st_mode & 0o7777,
                metadata.st_size,
                file_sha,
            )
            counts["regular"] += 1
            regular_bytes += metadata.st_size
        elif stat.S_ISLNK(metadata.st_mode):
            target = os.readlink(path)
            resolved = (path.parent / target).resolve(strict=False)
            try:
                resolved.relative_to(prefix)
            except ValueError as error:
                raise CapturedEnvironmentError(
                    f"candidate symlink escapes prefix: {relative}->{target}"
                ) from error
            record = (relative, "symlink", metadata.st_mode & 0o7777, 0, target)
            counts["symlink"] += 1
        else:
            raise CapturedEnvironmentError(f"special file in candidate prefix: {relative}")
        digest.update(
            json.dumps(record, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        )
        digest.update(b"\n")
    return {
        "prefix": str(prefix),
        "counts": counts,
        "regular_bytes": regular_bytes,
        "manifest_sha256": digest.hexdigest(),
        "python_sha256": _sha256((prefix / "bin" / "python").resolve()),
    }


def verify_ga_preprocess_runtime(*, deep: bool = False) -> CapturedEnvironment:
    return verify_captured_environment(
        EMMS_SOURCE_ROOT / "environment/ga-preprocess-runtime-v1.json",
        expected_kind="emms.ga-preprocess-runtime-lock",
        label="GA preprocess runtime",
        deep=deep,
    )


def verify_vhap_preprocess_runtime(*, deep: bool = False) -> CapturedEnvironment:
    return verify_captured_environment(
        EMMS_SOURCE_ROOT / "environment/vhap-preprocess-runtime-v1.json",
        expected_kind="emms.vhap-preprocess-runtime-lock",
        label="VHAP preprocess runtime",
        deep=deep,
    )


def verify_flux2_runtime(*, deep: bool = False) -> CapturedEnvironment:
    return verify_captured_environment(
        EMMS_SOURCE_ROOT / "environment/flux2-runtime-v1.json",
        expected_kind="emms.flux2-runtime-lock",
        label="FLUX2 runtime",
        deep=deep,
    )
