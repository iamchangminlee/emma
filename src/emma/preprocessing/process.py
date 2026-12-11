"""Offline subprocess boundary for target preprocessing."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from tempfile import gettempdir
from typing import Any, Mapping, Sequence

from emma.optimization.settings import PAPER_SETTINGS
from emma.paths import (
    EMMA_RESOURCE_ROOT,
    EMMS_CACHE_ROOT,
    EMMS_DATA_ROOT,
    EMMS_FINAL_PREFIX,
    EMMS_SOURCE_ROOT,
)
from emma.runtime.preprocess_assets import PreprocessAssets
from emma.runtime.environments import Environment
from emma.runtime.seeded_python import WorkerError, run_worker
from emma.runtime.gpu import SCIENTIFIC_RUNTIME, scientific_pythonpath, worker_environment


PYTHON = EMMS_FINAL_PREFIX / "bin" / "python"
ENVIRONMENT_RUNTIME = PYTHON.resolve().parents[1]
GA_ROOT = SCIENTIFIC_RUNTIME / "third_party" / "GaussianAvatar-Editor"


def _worker_tmp() -> Path:
    # PyTorch's shared-memory manager needs the longest VHAP worker socket path.
    suffix = b"/torch-shm-dir-XXXXXX/manager.sock"
    tmp = EMMS_CACHE_ROOT / "tmp"
    if len(os.fsencode(tmp)) + len(suffix) >= 108:
        tmp = Path(gettempdir())
        if len(os.fsencode(tmp)) + len(suffix) >= 108:
            raise WorkerError("Set TMPDIR or EMMA_DATA_ROOT to a shorter path for Linux multiprocessing sockets.")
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
    base = worker_environment(gpu, PAPER_SETTINGS.random_seed)
    pythonpath = os.pathsep.join(
        (
            base["PYTHONPATH"],
            str(assets.vhap_runtime),
            str(assets.geffnet_root),
            str(assets.star_root),
            str(assets.dsine_root),
        )
    )
    environment = {
        **base,
        "PATH": (
            f"{ENVIRONMENT_RUNTIME / 'bin'}:/usr/local/cuda-11.8/bin:/usr/bin:/bin"
        ),
        "PYTHONPATH": pythonpath,
        "DIFFUSERS_OFFLINE": "1",
        "LD_LIBRARY_PATH": str(ENVIRONMENT_RUNTIME / "lib"),
        "CUDA_HOME": "/usr/local/cuda-11.8",
        "U2NET_HOME": str(assets.u2net_model.parent),
        "FLUX2_MODEL_ID": str(assets.flux2_model),
        "EMMS_STAR_PREDICTOR": str(assets.star_predictor),
        "EMMS_STAR_MODEL": str(assets.star_model),
        "EMMS_STAR_WORK_ROOT": str(cache / "star"),
        "EMMS_RANDOM_SEED": str(PAPER_SETTINGS.random_seed),
        "TORCH_HOME": str(assets.dsine_encoder_checkpoint.parents[2]),
        "TORCH_EXTENSIONS_DIR": str(extension_cache),
    }
    environment.update({key: str(value) for key, value in directories.items()})
    return environment


def build_flux2_environment(
    base: Mapping[str, str], *, runtime: Environment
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
    base: Mapping[str, str], *, runtime: Environment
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
    base: Mapping[str, str], *, runtime: Environment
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
    if not _allowed_cwd(cwd):
        raise WorkerError(f"preprocessing directory outside installation or work area: {cwd}")
    return run_worker(
        "PREPROCESS", stage_id, argv, python=python, cwd=cwd,
        environment=environment, log_root=log_root, timeout=timeout,
    )
