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
    EMMS_SOURCE_ROOT,
)
from emma.preprocessing.context import TargetPreprocessContext
from emma.runtime.environments import Environment, verify_environment
from emma.runtime.seeded_python import WorkerError, run_worker
from emma.runtime.gpu import SCIENTIFIC_RUNTIME, worker_environment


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


def build_workers(context: TargetPreprocessContext, gpu: int, offload: str) -> dict[str, Worker]:
    """Share the offline settings, but isolate imports and CUDA extensions by profile."""
    assets = context.assets
    cache_key = hashlib.sha256(context.plan.run_id.encode()).hexdigest()[:16]
    cache = EMMS_CACHE_ROOT / "pre" / cache_key
    directories = {
        "HOME": cache / "home",
        "TMPDIR": _worker_tmp(),
        "XDG_CACHE_HOME": cache / "xdg",
        "HF_HOME": cache / "huggingface",
        "TORCH_EXTENSIONS_DIR": EMMS_CACHE_ROOT / "torch-extensions" / "unified-v5",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    base = {
        **worker_environment(gpu, PAPER_SETTINGS.random_seed),
        **{key: str(value) for key, value in directories.items()},
        "DIFFUSERS_OFFLINE": "1",
        "CUDA_HOME": "/usr/local/cuda-11.8",
        "U2NET_HOME": str(assets.u2net_model.parent),
        "FLUX2_MODEL_ID": str(assets.flux2_model),
        "EMMS_STAR_PREDICTOR": str(assets.star_predictor),
        "EMMS_STAR_MODEL": str(assets.star_model),
        "EMMS_STAR_WORK_ROOT": str(cache / "star"),
        "EMMS_RANDOM_SEED": str(PAPER_SETTINGS.random_seed),
        "TORCH_HOME": str(assets.dsine_encoder_checkpoint.parents[2]),
    }
    # FLUX uses only the core Python path, without the fitting tool imports.
    tools = (assets.vhap_runtime, assets.geffnet_root, assets.star_root, assets.dsine_root)
    fitting = dict(base, PYTHONPATH=os.pathsep.join([base["PYTHONPATH"], *map(str, tools)]))
    workers = {
        "ga": Worker("ga", fitting, context.paths.logs),
        "vhap": Worker("vhap", fitting, context.paths.logs),
        "flux": Worker("flux", base, context.paths.logs),
    }
    workers["flux"].bindings.update(flux2_weight_loading="safetensors-mmap", offload=offload)
    return workers


def profile_environment(base: Mapping[str, str], profile: str, runtime: Environment) -> dict[str, str]:
    """Select the CUDA libraries and Python search path for a single worker."""
    root = runtime.root
    site = root / "lib/python3.10/site-packages"
    libraries = [root / "lib", *sorted(site.glob("nvidia/*/lib")), "/usr/local/nvidia/lib", "/usr/local/nvidia/lib64"]
    env = dict(base, PATH=f"{root}/bin:/usr/bin:/bin", LD_LIBRARY_PATH=os.pathsep.join(map(str, libraries)))
    if profile == "flux":
        return env

    if profile == "ga":
        env["PATH"] = f"{root}/bin:/usr/local/cuda-11.8/bin:/usr/bin:/bin"
    elif profile == "vhap":
        env["CUDA_HOME"] = str(root)
    else:
        raise ValueError(f"Unknown preprocessing environment: {profile}")
    cache = f"{profile}-preprocess-v1-{runtime.manifest_sha256[:20]}"
    env["TORCH_EXTENSIONS_DIR"] = str(EMMS_CACHE_ROOT / "torch-extensions" / cache)
    return env


class Worker:
    """Keep a verified Python interpreter, its environment and its receipt together."""

    def __init__(self, name: str, base: Mapping[str, str], logs: Path):
        runtime = verify_environment(name)
        self.python = runtime.python
        self.environment = profile_environment(base, name, runtime)
        self.logs = logs
        self.key = "flux2_runtime" if name == "flux" else f"{name}_preprocess_runtime"
        self.record = {"root": str(runtime.root), "manifest_sha256": runtime.manifest_sha256}
        self.bindings = {self.key: str(runtime.root), f"{self.key}_manifest_sha256": runtime.manifest_sha256}

    def run(self, stage: str, argv: Sequence[str | Path], *, cwd: Path = GA_ROOT, timeout: int = 7200) -> dict[str, Any]:
        resolved = cwd.resolve(strict=True)
        if not any(resolved.is_relative_to(root) for root in (EMMS_SOURCE_ROOT, EMMS_DATA_ROOT, EMMA_RESOURCE_ROOT)):
            raise WorkerError(f"preprocessing directory outside installation or work area: {cwd}")
        return run_worker(
            "PREPROCESS", stage, [self.python, *argv], python=self.python, cwd=cwd,
            environment=self.environment, log_root=self.logs, timeout=timeout,
        )
