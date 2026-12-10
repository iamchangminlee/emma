"""Offline subprocess boundary for target preprocessing."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import gettempdir
from typing import Any, Mapping, Sequence

from emma.optimization.paper_recipe import FULL_V11_RECIPE
from emma.paths import (
    EMMA_RESOURCE_ROOT,
    EMMS_CACHE_ROOT,
    EMMS_DATA_ROOT,
    EMMS_FINAL_PREFIX,
    EMMS_SOURCE_ROOT,
    NETWORK_PREFIX,
)
from emma.runtime.preprocess_assets import PreprocessAssets
from emma.runtime.captured_environment import CapturedEnvironment
from emma.runtime.seeded_python import seeded_argv
from emma.runtime.scientific_smoke import SCIENTIFIC_RUNTIME, scientific_pythonpath


PYTHON = EMMS_FINAL_PREFIX / "bin" / "python"
ENVIRONMENT_RUNTIME = PYTHON.resolve().parents[1]
GA_ROOT = SCIENTIFIC_RUNTIME / "third_party" / "GaussianAvatar-Editor"


class PreprocessProcessError(RuntimeError):
    """Raised when an offline preprocessing subprocess fails."""

    def __init__(
        self,
        message: str,
        *,
        stage_id: str | None = None,
        log: Path | None = None,
        returncode: int | None = None,
    ) -> None:
        super().__init__(message)
        self.stage_id = stage_id
        self.log = log
        self.returncode = returncode


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _worker_tmp() -> Path:
    # PyTorch's shared-memory manager needs the longest VHAP worker socket path.
    suffix = b"/torch-shm-dir-XXXXXX/manager.sock"
    tmp = EMMS_CACHE_ROOT / "tmp"
    if len(os.fsencode(tmp)) + len(suffix) >= 108:
        tmp = Path(gettempdir())
        if len(os.fsencode(tmp)) + len(suffix) >= 108:
            raise PreprocessProcessError("Set TMPDIR or EMMA_DATA_ROOT to a shorter path for Linux multiprocessing sockets.")
    return tmp


def build_environment(
    *, run_id: str, gpu: int, assets: PreprocessAssets
) -> dict[str, str]:
    cache_key = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:16]
    cache = EMMS_CACHE_ROOT / "pre" / cache_key
    directories = {
        "HOME": cache / "home",
        "TMPDIR": _worker_tmp(),
        "XDG_CACHE_HOME": cache / "xdg",
        "HF_HOME": cache / "huggingface",
    }
    extension_cache = EMMS_CACHE_ROOT / "torch-extensions" / "unified-v5"
    extension_cache.mkdir(parents=True, exist_ok=True)
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    pythonpath = os.pathsep.join(
        (
            scientific_pythonpath(),
            str(assets.vhap_runtime),
            str(assets.geffnet_root),
            str(assets.star_root),
            str(assets.dsine_root),
        )
    )
    environment = {
        "PATH": (
            f"{ENVIRONMENT_RUNTIME / 'bin'}:/usr/local/cuda-11.8/bin:/usr/bin:/bin"
        ),
        "EMMA_DATA_ROOT": str(EMMS_DATA_ROOT),
        "EMMA_RESOURCE_ROOT": str(EMMA_RESOURCE_ROOT),
        "PYTHONPATH": pythonpath,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": str(FULL_V11_RECIPE.random_seed),
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "DIFFUSERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
        "LD_LIBRARY_PATH": str(ENVIRONMENT_RUNTIME / "lib"),
        "CUDA_HOME": "/usr/local/cuda-11.8",
        "U2NET_HOME": str(assets.u2net_model.parent),
        "FLUX2_MODEL_ID": str(assets.flux2_model),
        "EMMS_STAR_PREDICTOR": str(assets.star_predictor),
        "EMMS_STAR_MODEL": str(assets.star_model),
        "EMMS_STAR_WORK_ROOT": str(cache / "star"),
        "EMMS_RANDOM_SEED": str(FULL_V11_RECIPE.random_seed),
        "TORCH_HOME": str(assets.dsine_encoder_checkpoint.parents[2]),
        "TORCH_EXTENSIONS_DIR": str(extension_cache),
    }
    environment.update({key: str(value) for key, value in directories.items()})
    return environment


def build_flux2_environment(
    base: Mapping[str, str], *, runtime: CapturedEnvironment
) -> dict[str, str]:
    """Select the EMMS-owned Flux profile without leaking host environments."""

    environment = dict(base)
    site = runtime.root / "lib" / "python3.10" / "site-packages"
    nvidia_libraries = sorted(
        site.glob("nvidia/*/lib"), key=lambda path: path.as_posix()
    )
    environment.update(
        {
            "PATH": f"{runtime.root / 'bin'}:/usr/bin:/bin",
            "PYTHONPATH": scientific_pythonpath(),
            "LD_LIBRARY_PATH": os.pathsep.join(
                (
                    str(runtime.root / "lib"),
                    *(str(path) for path in nvidia_libraries),
                    "/usr/local/nvidia/lib",
                    "/usr/local/nvidia/lib64",
                )
            ),
        }
    )
    return environment


def build_ga_environment(
    base: Mapping[str, str], *, runtime: CapturedEnvironment
) -> dict[str, str]:
    """Select the exact Torch 2.3 profile used by the submitted GA stages."""

    environment = dict(base)
    site = runtime.root / "lib" / "python3.10" / "site-packages"
    nvidia_libraries = sorted(
        site.glob("nvidia/*/lib"), key=lambda path: path.as_posix()
    )
    environment.update(
        {
            "PATH": (
                f"{runtime.root / 'bin'}:/usr/local/cuda-11.8/bin:/usr/bin:/bin"
            ),
            "LD_LIBRARY_PATH": os.pathsep.join(
                (
                    str(runtime.root / "lib"),
                    *(str(path) for path in nvidia_libraries),
                    "/usr/local/nvidia/lib",
                    "/usr/local/nvidia/lib64",
                )
            ),
            "TORCH_EXTENSIONS_DIR": str(
                EMMS_CACHE_ROOT
                / "torch-extensions"
                / f"ga-preprocess-v1-{runtime.manifest_sha256[:20]}"
            ),
        }
    )
    return environment


def build_vhap_environment(
    base: Mapping[str, str], *, runtime: CapturedEnvironment
) -> dict[str, str]:
    """Select the exact Torch 2.5 profile used by submitted VHAP fitting."""

    environment = dict(base)
    site = runtime.root / "lib" / "python3.10" / "site-packages"
    nvidia_libraries = sorted(
        site.glob("nvidia/*/lib"), key=lambda path: path.as_posix()
    )
    environment.update(
        {
            "PATH": f"{runtime.root / 'bin'}:/usr/bin:/bin",
            "LD_LIBRARY_PATH": os.pathsep.join(
                (
                    str(runtime.root / "lib"),
                    *(str(path) for path in nvidia_libraries),
                    "/usr/local/nvidia/lib",
                    "/usr/local/nvidia/lib64",
                )
            ),
            "CUDA_HOME": str(runtime.root),
            "TORCH_EXTENSIONS_DIR": str(
                EMMS_CACHE_ROOT
                / "torch-extensions"
                / f"vhap-preprocess-v1-{runtime.manifest_sha256[:20]}"
            ),
        }
    )
    return environment


def _allowed_cwd(path: Path) -> bool:
    resolved = path.resolve(strict=True)
    return any(
        resolved == root or resolved.is_relative_to(root)
        for root in (EMMS_SOURCE_ROOT, EMMS_DATA_ROOT, EMMA_RESOURCE_ROOT)
    )


def run_process(
    stage_id: str,
    argv: Sequence[str | Path],
    *,
    environment: Mapping[str, str],
    log_root: Path,
    cwd: Path = GA_ROOT,
    timeout: int = 7200,
    python: Path = PYTHON,
) -> dict[str, Any]:
    command = [str(value) for value in argv]
    if not command or Path(command[0]) != python:
        raise PreprocessProcessError("preprocess subprocess must use EMMS Python")
    if not _allowed_cwd(cwd):
        raise PreprocessProcessError(f"preprocess cwd escapes EMMS: {cwd}")
    forbidden = ("/source/changmin/EMS4D", "/data/changmin/EMS4D", "/data2/changmin/EMS4D")
    if any(prefix in value for value in command for prefix in forbidden):
        raise PreprocessProcessError(f"legacy path in preprocess command: {command}")
    seeded = seeded_argv(command, int(environment["EMMS_RANDOM_SEED"]))
    effective = [*NETWORK_PREFIX, *seeded]
    log_root.mkdir(parents=True, exist_ok=True)
    log = log_root / f"{stage_id}.log"
    if os.path.lexists(log):
        for attempt in range(1, 1000):
            candidate = log_root / f"{stage_id}.retry-{attempt:03d}.log"
            if not os.path.lexists(candidate):
                log = candidate
                break
        else:
            raise PreprocessProcessError(f"no retry log name for {stage_id}")
    print(f"[EMMA-PREPROCESS] stage={stage_id} status=running log={log}", flush=True)
    with log.open("xb") as stream:
        completed = subprocess.run(
            effective,
            cwd=str(cwd),
            env=dict(environment),
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            shell=False,
            close_fds=True,
            check=False,
            timeout=timeout,
        )
        stream.flush()
        os.fsync(stream.fileno())
    record = {
        "stage_id": stage_id,
        "argv": command,
        "seeded_argv": seeded,
        "network_argv": effective,
        "cwd": str(cwd),
        "returncode": completed.returncode,
        "log": str(log),
        "log_sha256": _sha256(log),
    }
    if completed.returncode:
        raise PreprocessProcessError(
            f"preprocess stage failed: {stage_id} (exit {completed.returncode}); see {log}",
            stage_id=stage_id,
            log=log,
            returncode=completed.returncode,
        )
    print(f"[EMMA-PREPROCESS] stage={stage_id} status=ok", flush=True)
    return record


__all__ = [
    "GA_ROOT",
    "PYTHON",
    "PreprocessProcessError",
    "build_environment",
    "build_flux2_environment",
    "build_ga_environment",
    "build_vhap_environment",
    "run_process",
]
