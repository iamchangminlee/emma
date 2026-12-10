"""Import exact symbols from the pinned GaussianAvatar dependency tree."""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path, PurePosixPath
import sys
from types import ModuleType
from typing import Any

from emma.runtime.dependency_lock import (
    DependencyLockError,
    verify_scientific_dependencies,
)


class GaussianAvatarAdapterError(RuntimeError):
    """Raised when an external GA module cannot be authenticated exactly."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_module_paths(module_name: str) -> tuple[PurePosixPath, PurePosixPath]:
    if not module_name or any(
        not part or not part.isidentifier() for part in module_name.split(".")
    ):
        raise GaussianAvatarAdapterError(f"unsafe GA module name: {module_name!r}")
    base = PurePosixPath(*module_name.split("."))
    module = base.with_suffix(".py")
    package = base / "__init__.py"
    if any(path.is_absolute() or ".." in path.parts for path in (module, package)):
        raise GaussianAvatarAdapterError(f"unsafe GA module path: {base}")
    return module, package


def gaussian_avatar_module(module_name: str, *, sha256: str) -> ModuleType:
    """Load one module only when its pinned source file matches ``sha256``."""

    if len(sha256) != 64 or any(character not in "0123456789abcdef" for character in sha256):
        raise GaussianAvatarAdapterError("GA module SHA-256 is invalid")
    try:
        dependencies = verify_scientific_dependencies()
    except DependencyLockError as error:
        raise GaussianAvatarAdapterError("GA dependency verification failed") from error
    root = dependencies.gaussian_avatar_editor
    candidates = [
        root.joinpath(*relative.parts)
        for relative in _relative_module_paths(module_name)
    ]
    matches = [
        path
        for path in candidates
        if path.is_file() and not path.is_symlink() and _sha256(path) == sha256
    ]
    if len(matches) != 1:
        raise GaussianAvatarAdapterError(
            f"GA module identity mismatch: {module_name}: {candidates}"
        )
    source = matches[0]

    loaded = sys.modules.get(module_name)
    if loaded is None:
        root_text = str(root)
        if root_text not in sys.path:
            # Append rather than prepend: EMMS modules always retain import
            # precedence over external packages.
            sys.path.append(root_text)
        loaded = importlib.import_module(module_name)
    origin_text = getattr(loaded, "__file__", None)
    if not origin_text:
        raise GaussianAvatarAdapterError(f"GA module has no source origin: {module_name}")
    origin = Path(origin_text).resolve(strict=True)
    if origin != source.resolve(strict=True) or origin.is_symlink() or _sha256(origin) != sha256:
        raise GaussianAvatarAdapterError(
            f"GA module resolved from an unpinned origin: {module_name}: {origin}"
        )
    return loaded


def gaussian_avatar_symbol(module_name: str, symbol: str, *, sha256: str) -> Any:
    """Return one named symbol from an authenticated GA module."""

    if not symbol.isidentifier():
        raise GaussianAvatarAdapterError(f"unsafe GA symbol name: {symbol!r}")
    module = gaussian_avatar_module(module_name, sha256=sha256)
    try:
        return getattr(module, symbol)
    except AttributeError as error:
        raise GaussianAvatarAdapterError(
            f"GA module {module_name} has no symbol {symbol}"
        ) from error


__all__ = [
    "GaussianAvatarAdapterError",
    "gaussian_avatar_module",
    "gaussian_avatar_symbol",
]
