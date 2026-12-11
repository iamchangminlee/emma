"""Verify the installed GA, VHAP, and FLUX application profiles."""

from dataclasses import dataclass
import json
from pathlib import Path

from emma.paths import EMMA_RESOURCE_ROOT, EMMS_ENV_ROOT, EMMS_SOURCE_ROOT
from emma.runtime.integrity import sha256_bytes, sha256_file


class EnvironmentError(RuntimeError):
    """The pinned conda profile is missing or changed."""


@dataclass(frozen=True)
class Environment:
    root: Path
    python: Path
    manifest_sha256: str


def verify_environment(name: str) -> Environment:
    lock = EMMS_SOURCE_ROOT / "environment/linux" / f"{name}.json"
    stamp = EMMA_RESOURCE_ROOT / ".emma-install" / f"{name}.done"
    try:
        if lock.is_symlink() or stamp.is_symlink():
            raise ValueError("symlinked profile lock or installation stamp")
        lock_data = lock.read_bytes()
        lock_hash = sha256_bytes(lock_data)
        if stamp.read_text() != lock_hash:
            raise ValueError("installation stamp differs from the profile lock")
        spec = json.loads(lock_data)
        root = EMMS_ENV_ROOT / spec["directory"]
        python = root / "bin/python"
        if root.resolve(strict=True) != root:
            raise ValueError("environment directory is redirected")
        resolved = python.resolve(strict=True)
        resolved.relative_to(root)

        # Conda can relocate the executable after verifying its package.
        pin = spec["interpreter"]
        record_path = root / "conda-meta" / pin["record"]
        if record_path.resolve(strict=True) != record_path:
            raise ValueError("conda metadata is redirected")
        record = json.loads(record_path.read_text())
        if record["sha256"] != pin["package_sha256"]:
            raise ValueError("Python package differs from the profile lock")
        executable = next(item for item in record["paths_data"]["paths"] if item["_path"] == "bin/python3.10")
        if (executable["sha256"] != pin["file_sha256"]
                or sha256_file(resolved) != executable.get("sha256_in_prefix", executable["sha256"])):
            raise ValueError("Python executable differs from the installed package")
    except (OSError, KeyError, StopIteration, TypeError, ValueError) as error:
        raise EnvironmentError(f"Run bash install.sh to repair the {name} runtime: {error}") from error
    return Environment(root=root, python=python, manifest_sha256=lock_hash)
