"""Verify the installed runtime entry points against the release lock."""

from dataclasses import dataclass
from pathlib import Path
import re

from emma.paths import EMMS_DEPENDENCY_SOURCE_ROOT, EMMS_SOURCE_ROOT
from emma.runtime.integrity import sha256_file, verified_document

LOCK_PATH = EMMS_SOURCE_ROOT / "environment/scientific-runtime-lock.json"


class DependencyLockError(RuntimeError):
    """The local runtime differs from the public release."""


@dataclass(frozen=True)
class ScientificDependencies:
    scientific_runtime: Path
    gaussian_avatar_editor: Path
    vhap: Path
    required_entrypoints: dict[str, str]


def resolve_scientific_dependencies() -> ScientificDependencies:
    lock = verified_document(LOCK_PATH, "lock_sha256")
    directory = lock.get("runtime_directory")
    if not isinstance(directory, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", directory):
        raise DependencyLockError("invalid runtime directory in dependency lock")
    entries = lock.get("required_entrypoints")
    if not isinstance(entries, dict) or not entries:
        raise DependencyLockError("missing runtime entry points")
    for name, digest in entries.items():
        if (not Path(name).parts or Path(name).is_absolute() or ".." in Path(name).parts
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise DependencyLockError(f"invalid runtime entry point: {name}")
    root = EMMS_DEPENDENCY_SOURCE_ROOT / directory
    return ScientificDependencies(root, root / "third_party/GaussianAvatar-Editor",
                                  root / "third_party/VHAP", entries)


def verify_scientific_dependencies(
    dependencies: ScientificDependencies | None = None,
) -> ScientificDependencies:
    """The installer checks the archive. Check active files again before use."""
    resolved = dependencies or resolve_scientific_dependencies()
    root = resolved.scientific_runtime
    if not root.is_dir() or root.is_symlink():
        raise DependencyLockError(f"missing or unsafe runtime: {root}")
    for relative, expected in resolved.required_entrypoints.items():
        path = root / relative
        if (not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve())
                or sha256_file(path) != expected):
            raise DependencyLockError(f"run bash install.sh to restore the pinned file: {path}")
    return resolved
