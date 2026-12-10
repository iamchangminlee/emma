"""Read and verify a separately captured optimizer input for older runs."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

from emma.paths import EMMS_DATA_ROOT
from emma.runtime.integrity import sha256_file
from emma.runtime.profile import fingerprint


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


__all__ = [
    "OptimizationSupplementError",
    "load_optimizer_supplement",
]
