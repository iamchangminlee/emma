"""Check CUDA and imports in the installed EMMA runtime."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

from emma.paths import (
    EMMA_RESOURCE_ROOT,
    EMMS_CACHE_ROOT,
    EMMS_DATA_ROOT,
    EMMS_FINAL_PREFIX,
    EMMS_RUNTIME_ROOT,
    EMMS_SOURCE_ROOT,
    EMMS_STAGING_ROOT,
    EMMS_UNIFIED_V5_CANDIDATE_PREFIX,
    NETWORK_PREFIX,
)
from emma.runtime.dependency_lock import (
    DependencyLockError,
    resolve_scientific_dependencies,
    verify_scientific_dependencies,
)
from emma.runtime.integrity import fingerprint

SCIENTIFIC_DEPENDENCIES = resolve_scientific_dependencies()
SCIENTIFIC_RUNTIME = SCIENTIFIC_DEPENDENCIES.scientific_runtime
GA_ANALYSIS_RUNTIME = SCIENTIFIC_DEPENDENCIES.analysis_runtime
SMOKE_ROOT = EMMS_DATA_ROOT / "runtime" / "smoke-receipts" / "unified-v5"
SMOKE_LOG_ROOT = EMMS_DATA_ROOT / "staging" / "environment-v5" / "smoke-logs"


class ScientificSmokeError(RuntimeError):
    """Raised when the unified scientific runtime cannot execute safely."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def scientific_pythonpath() -> str:
    try:
        dependencies = verify_scientific_dependencies(SCIENTIFIC_DEPENDENCIES)
    except DependencyLockError as error:
        raise ScientificSmokeError("scientific dependency verification failed") from error
    roots = (
        EMMS_SOURCE_ROOT / "src",
        dependencies.scientific_runtime,
        dependencies.analysis_runtime,
        dependencies.gaussian_avatar_editor,
        dependencies.vhap,
    )
    for root in roots:
        if not root.is_dir() or root.is_symlink():
            raise ScientificSmokeError(f"missing or unsafe scientific source root: {root}")
    return os.pathsep.join(str(root) for root in roots)


def _write_receipt(path: Path, payload: dict[str, object]) -> None:
    document = dict(payload)
    document["receipt_payload_sha256"] = fingerprint(document)
    encoded = (
        json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
        0o444,
    )
    try:
        view = memoryview(encoded)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise ScientificSmokeError("short write while publishing smoke receipt")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def run_scientific_smoke(
    *, gpu: int = 0, prefix: Path = EMMS_FINAL_PREFIX
) -> Path:
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise ScientificSmokeError("gpu must be a non-negative integer")
    allowed = {EMMS_FINAL_PREFIX, EMMS_UNIFIED_V5_CANDIDATE_PREFIX}
    if prefix not in allowed:
        raise ScientificSmokeError(f"unsupported EMMS environment prefix: {prefix}")
    python = prefix / "bin" / "python"
    if not python.is_file() or prefix.is_symlink():
        raise ScientificSmokeError(f"EMMS environment is missing: {prefix}")
    environment_runtime = python.resolve().parents[1]

    attempt_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:12]
    )
    log_root = SMOKE_LOG_ROOT / attempt_id
    cache_root = EMMS_CACHE_ROOT / "scientific-smoke" / attempt_id
    for directory in (
        SMOKE_ROOT,
        SMOKE_LOG_ROOT,
        log_root,
        cache_root,
        cache_root / "home",
        cache_root / "tmp",
        cache_root / "torch",
        cache_root / "xdg",
    ):
        directory.mkdir(parents=True, exist_ok=False if directory in {log_root, cache_root} else True)

    command = (
        str(python),
        "-m",
        "emma.runtime.scientific_smoke",
    )
    environment = {
        "PATH": f"{environment_runtime / 'bin'}:/usr/bin:/bin",
        "HOME": str(cache_root / "home"),
        "TMPDIR": str(cache_root / "tmp"),
        "XDG_CACHE_HOME": str(cache_root / "xdg"),
        "TORCH_HOME": str(cache_root / "torch"),
        "EMMA_DATA_ROOT": str(EMMS_DATA_ROOT),
        "EMMA_RESOURCE_ROOT": str(EMMA_RESOURCE_ROOT),
        "PYTHONPATH": scientific_pythonpath(),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HF_HUB_OFFLINE": "1",
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
    }
    completed = subprocess.run(
        [*NETWORK_PREFIX, *command],
        cwd=str(SCIENTIFIC_RUNTIME),
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        close_fds=True,
        check=False,
        timeout=300,
    )
    stdout = log_root / "stdout.log"
    stderr = log_root / "stderr.log"
    stdout.write_bytes(completed.stdout)
    stderr.write_bytes(completed.stderr)
    if completed.returncode:
        raise ScientificSmokeError(
            f"scientific smoke failed with {completed.returncode}; see {stderr}"
        )
    lines = [line for line in completed.stdout.decode("utf-8").splitlines() if line]
    if not lines:
        raise ScientificSmokeError("scientific smoke produced no JSON result")
    try:
        result = json.loads(lines[-1])
    except json.JSONDecodeError as error:
        raise ScientificSmokeError("scientific smoke result is not JSON") from error
    if result.get("imports") != "ok" or result.get("cuda_available") is not True:
        raise ScientificSmokeError(f"scientific smoke result failed: {result}")

    receipt = SMOKE_ROOT / f"{attempt_id}.json"
    _write_receipt(
        receipt,
        {
            "schema_version": 1,
            "kind": "emms.unified-v5-scientific-smoke-receipt",
            "status": "completed",
            "verification": {
                "status": "gpu_smoke_passed",
                "scope": "imports and one GPU extension operation",
            },
            "attempt_id": attempt_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "prefix": str(prefix),
            "python_sha256": _sha256(python.resolve()),
            "scientific_runtime": str(SCIENTIFIC_RUNTIME),
            "gpu_request": gpu,
            "command": list(command),
            "network_argv": [*NETWORK_PREFIX, *command],
            "network_fallback": False,
            "legacy_paths_opened": 0,
            "result": result,
            "logs": {
                "stdout": str(stdout),
                "stdout_sha256": _sha256(stdout),
                "stderr": str(stderr),
                "stderr_sha256": _sha256(stderr),
            },
        },
    )
    return receipt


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

    import ems4d.analysis.build_front_hair_overlap  # noqa: F401
    import ems4d.analysis.render_route_maps  # noqa: F401
    import ems4d.gpt.style_frontal_flux2  # noqa: F401
    import ems4d.optimization.run  # noqa: F401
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
