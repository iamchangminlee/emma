"""Identify the EMMA sources used by training and by the release check."""

from collections.abc import Iterable

from emma.paths import EMMS_SOURCE_ROOT
from emma.runtime.integrity import fingerprint, sha256_file, verified_document

RELEASE_SEAL = EMMS_SOURCE_ROOT / "configs/releases/source_lock.json"
SOURCE = EMMS_SOURCE_ROOT / "src/emma"


def implementation_fingerprint(*, fitting_only: bool = False) -> str:
    """Doctor checks every source. Fitting ignores the CLI and video packaging."""
    files = (p.relative_to(SOURCE) for p in SOURCE.rglob("*.py"))
    return source_fingerprint(
        path.as_posix() for path in files
        if not fitting_only or (path.parts[0] != "commands" and path.as_posix() not in {
            "cli.py", "runtime/media_runtime.py",
        })
    )


def source_fingerprint(relative_paths: Iterable[str]) -> str:
    return fingerprint({name: sha256_file(SOURCE / name) for name in sorted(relative_paths)})


def matches_release() -> bool:
    release = verified_document(RELEASE_SEAL, "seal_sha256")
    return implementation_fingerprint() == release["implementation_sha256"]
