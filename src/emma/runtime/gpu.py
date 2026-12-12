"""Check CUDA and imports in the installed EMMA runtime."""

from __future__ import annotations

import json
import os
import subprocess
from tempfile import TemporaryDirectory

from emma.paths import (
    EMMA_RESOURCE_ROOT,
    EMMS_CACHE_ROOT,
    EMMS_DATA_ROOT,
    EMMS_FINAL_PREFIX,
    EMMS_SOURCE_ROOT,
    NETWORK_PREFIX,
)
from emma.runtime.dependency_lock import (
    DependencyLockError,
    resolve_scientific_dependencies,
    verify_scientific_dependencies,
)

SCIENTIFIC_DEPENDENCIES = resolve_scientific_dependencies()
SCIENTIFIC_RUNTIME = SCIENTIFIC_DEPENDENCIES.scientific_runtime


class GPUCheckError(RuntimeError):
    """Raised when the unified scientific runtime cannot execute safely."""


def scientific_pythonpath() -> str:
    try:
        dependencies = verify_scientific_dependencies(SCIENTIFIC_DEPENDENCIES)
    except DependencyLockError as error:
        raise GPUCheckError("scientific dependency verification failed") from error
    roots = (
        EMMS_SOURCE_ROOT / "src",
        dependencies.scientific_runtime,
        dependencies.gaussian_avatar_editor,
        dependencies.vhap,
    )
    for root in roots:
        if not root.is_dir() or root.is_symlink():
            raise GPUCheckError(f"missing or unsafe scientific source root: {root}")
    return os.pathsep.join(str(root) for root in roots)


def worker_environment(gpu: int, seed: int) -> dict[str, str]:
    """Common offline environment for all three paper stages."""
    return {
        "EMMA_DATA_ROOT": str(EMMS_DATA_ROOT),
        "EMMA_RESOURCE_ROOT": str(EMMA_RESOURCE_ROOT),
        "PYTHONPATH": scientific_pythonpath(),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": str(seed),
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
    }


def check_gpu(*, gpu: int = 0) -> None:
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise GPUCheckError("gpu must be a non-negative integer")
    python = EMMS_FINAL_PREFIX / "bin" / "python"
    if not python.is_file() or EMMS_FINAL_PREFIX.is_symlink():
        raise GPUCheckError(f"EMMA environment is missing: {EMMS_FINAL_PREFIX}")
    EMMS_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="gpu-", dir=EMMS_CACHE_ROOT) as cache:
        env = worker_environment(gpu, seed=0)
        env.update(
            PATH=f"{python.resolve().parent}:/usr/bin:/bin",
            HOME=cache, TMPDIR=cache, XDG_CACHE_HOME=cache, TORCH_HOME=cache,
        )
        completed = subprocess.run(
            [*NETWORK_PREFIX, str(python), "-m", "emma.runtime.gpu"],
            cwd=SCIENTIFIC_RUNTIME, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=300,
        )
        if completed.returncode:
            log = EMMS_CACHE_ROOT / f"{os.path.basename(cache)}.log"
            with log.open("xb") as stream:
                stream.write(completed.stdout + completed.stderr)
            raise GPUCheckError(f"GPU check exited with {completed.returncode}. See {log}")
    lines = [line for line in completed.stdout.decode("utf-8").splitlines() if line]
    if not lines:
        raise GPUCheckError("scientific smoke produced no JSON result")
    try:
        result = json.loads(lines[-1])
    except json.JSONDecodeError as error:
        raise GPUCheckError("scientific smoke result is not JSON") from error
    if result.get("imports") != "ok" or result.get("cuda_available") is not True:
        raise GPUCheckError(f"scientific smoke result failed: {result}")


def main() -> int:
    import chumpy
    import diff_gaussian_rasterization  # noqa: F401
    import nvdiffrast.torch  # noqa: F401
    import pytorch3d  # noqa: F401
    import simple_knn._C  # noqa: F401
    import tokenizers
    import torch
    import transformers
    from pytorch3d.ops import knn_points
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation  # noqa: F401

    source = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
        dtype=torch.float32,
        device="cuda",
    )
    target = torch.tensor(
        [[[0.0, 0.0, 0.0]]],
        dtype=torch.float32,
        device="cuda",
    )
    distances = knn_points(source, target, K=1).dists.cpu().tolist()

    import emma.algorithms.editability.routes.build  # noqa: F401
    import emma.algorithms.editability.hair  # noqa: F401
    import emma.preprocessing.texture_completion  # noqa: F401
    import vhap.model.flame  # noqa: F401
    import vhap.model.tracker  # noqa: F401

    print(
        json.dumps(
            {
                "cuda_available": torch.cuda.is_available(),
                "cuda_device_count": torch.cuda.device_count(),
                "chumpy": chumpy.__version__,
                "device_name": torch.cuda.get_device_name(0),
                "imports": "ok",
                "knn_distances": distances,
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "tokenizers": tokenizers.__version__,
                "transformers": transformers.__version__,
            },
            sort_keys=True,
        )
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
