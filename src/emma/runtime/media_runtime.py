"""Materialize and verify the sealed FFmpeg runtime used for MP4 output."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import uuid
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.request import Request, urlopen
from zipfile import ZipFile

from emma.paths import (
    EMMA_RESOURCE_ROOT,
    EMMS_RUNTIME_ROOT,
    EMMS_SOURCE_ROOT,
    captured_path,
)
from emma.runtime.integrity import fingerprint

LOCK_PATH = EMMS_SOURCE_ROOT / "environment" / "media-runtime-v1.json"
MEDIA_ROOT = EMMS_RUNTIME_ROOT / "media"


class MediaRuntimeError(RuntimeError):
    """Raised when the immutable media runtime is absent or changed."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_lock() -> dict[str, Any]:
    document = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    claimed = document.pop("lock_payload_sha256", None)
    if claimed != fingerprint(document):
        raise MediaRuntimeError("media-runtime lock digest mismatch")
    document["lock_payload_sha256"] = claimed
    if (
        document.get("kind") != "emms.media-runtime-lock"
        or document.get("status") != "qualified_artifact_input"
        or document.get("network_fallback") is not False
    ):
        raise MediaRuntimeError("media-runtime lock is not qualified offline input")
    return document


def _confined(path: Path, root: Path, *, label: str) -> Path:
    try:
        path.relative_to(root)
    except ValueError as error:
        raise MediaRuntimeError(f"{label} escapes {root}: {path}") from error
    return path


def _real_file(path: Path, *, size: int, digest: str, label: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise MediaRuntimeError(f"missing or unsafe {label}: {path}")
    if path.stat().st_size != size or _sha256(path) != digest:
        raise MediaRuntimeError(f"{label} identity mismatch: {path}")


def _tree_identity(root: Path) -> dict[str, int | str]:
    digest = hashlib.sha256()
    file_count = 0
    size_bytes = 0
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        metadata = path.lstat()
        mode = stat.S_IMODE(metadata.st_mode)
        if path.is_symlink():
            raise MediaRuntimeError(f"media runtime contains a symlink: {path}")
        if path.is_dir():
            record = f"d\0{relative}\0{mode:o}\n".encode("utf-8")
        elif path.is_file():
            file_digest = _sha256(path)
            record = (
                f"f\0{relative}\0{mode:o}\0{metadata.st_size}\0{file_digest}\n"
            ).encode("utf-8")
            file_count += 1
            size_bytes += metadata.st_size
        else:
            raise MediaRuntimeError(f"unsupported media runtime entry: {path}")
        digest.update(record)
    return {
        "tree_sha256": digest.hexdigest(),
        "file_count": file_count,
        "size_bytes": size_bytes,
    }


def verify_media_runtime() -> dict[str, Any]:
    """Authenticate the wheel, extracted tree, and executable version."""

    lock = _load_lock()
    wheel_record = lock["wheel"]
    wheel = _confined(captured_path(wheel_record["path"]), EMMA_RESOURCE_ROOT, label="wheel")
    if wheel.name != wheel_record["filename"]:
        raise MediaRuntimeError("media-runtime wheel filename mismatch")
    _real_file(
        wheel,
        size=int(wheel_record["size_bytes"]),
        digest=str(wheel_record["sha256"]),
        label="media-runtime wheel",
    )
    runtime_record = lock["runtime"]
    root = _confined(captured_path(runtime_record["root"]), MEDIA_ROOT, label="runtime")
    if not root.is_dir() or root.is_symlink():
        raise MediaRuntimeError(f"missing or unsafe media runtime: {root}")
    identity = _tree_identity(root)
    expected_identity = {
        key: runtime_record[key]
        for key in ("tree_sha256", "file_count", "size_bytes")
    }
    if identity != expected_identity:
        raise MediaRuntimeError(f"media runtime tree changed: {identity}")
    binary_record = lock["ffmpeg"]
    binary = root / binary_record["relative_path"]
    _real_file(
        binary,
        size=int(binary_record["size_bytes"]),
        digest=str(binary_record["sha256"]),
        label="FFmpeg executable",
    )
    if not os.access(binary, os.X_OK):
        raise MediaRuntimeError(f"FFmpeg is not executable: {binary}")
    completed = subprocess.run(
        [str(binary), "-version"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
        timeout=30,
    )
    version_line = completed.stdout.splitlines()[0] if completed.stdout else ""
    if completed.returncode or version_line != binary_record["version_line"]:
        raise MediaRuntimeError("FFmpeg executable/version mismatch")
    return {
        "lock_path": str(LOCK_PATH),
        "lock_sha256": _sha256(LOCK_PATH),
        "lock_payload_sha256": lock["lock_payload_sha256"],
        "package": dict(lock["package"]),
        "pythonpath": str(root),
        "runtime": {"root": str(root), **identity},
        "ffmpeg": {"path": str(binary), **dict(binary_record)},
        "network_fallback": False,
    }


def _ensure_media_root() -> None:
    current = EMMA_RESOURCE_ROOT
    for component in MEDIA_ROOT.relative_to(EMMA_RESOURCE_ROOT).parts:
        current /= component
        if current.exists():
            if not current.is_dir() or current.is_symlink():
                raise MediaRuntimeError(f"unsafe media directory: {current}")
        else:
            current.mkdir(mode=0o755)


def acquire_media_wheel() -> dict[str, Any]:
    """Download the one locked wheel; runtime materialization stays offline."""

    lock = _load_lock()
    record = lock["wheel"]
    wheel = _confined(captured_path(record["path"]), EMMA_RESOURCE_ROOT, label="wheel")
    if wheel.exists():
        _real_file(
            wheel,
            size=int(record["size_bytes"]),
            digest=str(record["sha256"]),
            label="media-runtime wheel",
        )
        return {
            "path": str(wheel),
            "size_bytes": wheel.stat().st_size,
            "sha256": _sha256(wheel),
            "network_downloaded": False,
        }
    parent = wheel.parent
    current = EMMA_RESOURCE_ROOT
    for component in parent.relative_to(EMMA_RESOURCE_ROOT).parts:
        current /= component
        if current.exists():
            if not current.is_dir() or current.is_symlink():
                raise MediaRuntimeError(f"unsafe wheel directory: {current}")
        else:
            current.mkdir(mode=0o755)
    temporary = parent / f".{wheel.name}.part-{uuid.uuid4().hex}"
    descriptor = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
        0o600,
    )
    try:
        request = Request(str(record["url"]), headers={"User-Agent": "EMMS/1 media-lock"})
        with os.fdopen(descriptor, "wb") as target:
            with urlopen(request, timeout=60) as source:
                shutil.copyfileobj(source, target, 1024 * 1024)
                target.flush()
                os.fsync(target.fileno())
        _real_file(
            temporary,
            size=int(record["size_bytes"]),
            digest=str(record["sha256"]),
            label="downloaded media-runtime wheel",
        )
        temporary.chmod(0o444)
        os.rename(temporary, wheel)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise
    return {
        "path": str(wheel),
        "size_bytes": wheel.stat().st_size,
        "sha256": _sha256(wheel),
        "network_downloaded": True,
    }


def materialize_media_runtime() -> dict[str, Any]:
    """Extract the locked wheel without network or installer side effects."""

    lock = _load_lock()
    destination = _confined(captured_path(lock["runtime"]["root"]), MEDIA_ROOT, label="runtime")
    if destination.exists():
        return verify_media_runtime()
    wheel_record = lock["wheel"]
    wheel = _confined(captured_path(wheel_record["path"]), EMMA_RESOURCE_ROOT, label="wheel")
    _real_file(
        wheel,
        size=int(wheel_record["size_bytes"]),
        digest=str(wheel_record["sha256"]),
        label="media-runtime wheel",
    )
    _ensure_media_root()
    temporary = MEDIA_ROOT / f".{destination.name}.tmp-{uuid.uuid4().hex}"
    temporary.mkdir(mode=0o700)
    binary_relative = PurePosixPath(lock["ffmpeg"]["relative_path"])
    try:
        with ZipFile(wheel) as archive:
            for member in archive.infolist():
                relative = PurePosixPath(member.filename)
                if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                    raise MediaRuntimeError(f"unsafe wheel member: {member.filename}")
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise MediaRuntimeError(f"wheel member is a symlink: {member.filename}")
                output = temporary.joinpath(*relative.parts)
                if member.is_dir():
                    output.mkdir(parents=True, exist_ok=True)
                    continue
                output.parent.mkdir(parents=True, exist_ok=True)
                descriptor = os.open(
                    output,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
                    0o600,
                )
                try:
                    with archive.open(member) as source, os.fdopen(
                        descriptor, "wb", closefd=False
                    ) as target:
                        shutil.copyfileobj(source, target, 1024 * 1024)
                        target.flush()
                        os.fsync(target.fileno())
                finally:
                    os.close(descriptor)
        binary = temporary.joinpath(*binary_relative.parts)
        for path in temporary.rglob("*"):
            if path.is_file():
                path.chmod(0o555 if path == binary else 0o444)
        directories = [path for path in temporary.rglob("*") if path.is_dir()]
        for path in sorted(directories, key=lambda item: len(item.parts), reverse=True):
            path.chmod(0o555)
        temporary.chmod(0o555)
        identity = _tree_identity(temporary)
        expected = {
            key: lock["runtime"][key]
            for key in ("tree_sha256", "file_count", "size_bytes")
        }
        if identity != expected:
            raise MediaRuntimeError(f"materialized media tree mismatch: {identity}")
        os.rename(temporary, destination)
    except BaseException:
        if temporary.exists():
            temporary.chmod(0o700)
            for path in temporary.rglob("*"):
                if not path.is_symlink():
                    path.chmod(0o700 if path.is_dir() else 0o600)
            shutil.rmtree(temporary)
        raise
    return verify_media_runtime()


def append_media_pythonpath(
    environment: dict[str, str], artifacts: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Append the verified, non-overriding media package root in place."""

    if artifacts is None:
        artifacts = verify_media_runtime()
    current = environment.get("PYTHONPATH", "")
    roots = [value for value in current.split(os.pathsep) if value]
    media_root = artifacts["pythonpath"]
    if media_root not in roots:
        roots.append(media_root)
    environment["PYTHONPATH"] = os.pathsep.join(roots)
    return artifacts


__all__ = [
    "LOCK_PATH",
    "MEDIA_ROOT",
    "MediaRuntimeError",
    "acquire_media_wheel",
    "append_media_pythonpath",
    "materialize_media_runtime",
    "verify_media_runtime",
]
