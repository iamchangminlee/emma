"""Identify the EMMA sources used by training and by the release check."""

from collections.abc import Iterable

from emma.paths import EMMS_SOURCE_ROOT
from emma.runtime.integrity import fingerprint, sha256_file, verified_document

RELEASE_SEAL = EMMS_SOURCE_ROOT / "configs/releases/source_lock.json"
SOURCE = EMMS_SOURCE_ROOT / "src/emma"


def implementation_fingerprint() -> str:
    # ponytail: Hash the whole package while fitting code lives under src/emma.
    # Declare and include additional source roots if fitting gains external plugins.
    return source_fingerprint(path.relative_to(SOURCE).as_posix() for path in SOURCE.rglob("*.py"))


def source_fingerprint(relative_paths: Iterable[str]) -> str:
    return fingerprint({name: sha256_file(SOURCE / name) for name in sorted(relative_paths)})


def matches_release() -> bool:
    release = verified_document(RELEASE_SEAL, "seal_sha256")
    return implementation_fingerprint() == release["implementation_sha256"]
