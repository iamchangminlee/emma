"""Configure GPU workers and validate completed morphing stages."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from emma.optimization.context import OptimizationContext
from emma.optimization.settings import PAPER_SETTINGS
from emma.paths import (
    EMMS_CACHE_ROOT,
    EMMS_FINAL_PREFIX,
)
from emma.runtime.integrity import fingerprint, write_exclusive
from emma.runtime.gpu import SCIENTIFIC_RUNTIME, worker_environment
from emma.runtime.integrity import sha256_file as sha256

PYTHON = EMMS_FINAL_PREFIX / "bin" / "python"
ENVIRONMENT_RUNTIME = PYTHON.resolve().parents[1]
GA_ROOT = SCIENTIFIC_RUNTIME / "third_party" / "GaussianAvatar-Editor"


class OptimizationProcessError(RuntimeError):
    """Raised when an optimization process or receipt fails closed."""


def build_environment(
    *, run_id: str, gpu: int, output_root: Path, bindings: Mapping[str, Path | str]
) -> dict[str, str]:
    cache = EMMS_CACHE_ROOT / run_id / "optimization"
    directories = {
        "HOME": cache / "home",
        "TMPDIR": cache / "tmp",
        "XDG_CACHE_HOME": cache / "xdg",
        "TORCH_HOME": cache / "torch",
        "HF_HOME": cache / "transformers",
        "TORCH_EXTENSIONS_DIR": cache / "torch-extensions",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    environment = {
        **worker_environment(gpu, PAPER_SETTINGS.random_seed),
        "PATH": f"{ENVIRONMENT_RUNTIME / 'bin'}:/usr/bin:/bin",
        "TORCH_CUDA_ARCH_LIST": "8.6",
        "MAX_JOBS": "8",
        "LD_LIBRARY_PATH": str(ENVIRONMENT_RUNTIME / "lib"),
        "EMS4D_ROOT": str(SCIENTIFIC_RUNTIME),
        "GA_ROOT": str(GA_ROOT),
        "EMS4D_OUTPUT_ROOT": str(output_root),
        "OUTPUT_ROOT": str(output_root),
        "EMS4D_HEADONLY_FAST": "1",
    }
    environment.update({key: str(value) for key, value in directories.items()})
    environment.update({key: str(value) for key, value in bindings.items()})
    if any("/EMS4D/" in value or value.endswith("/EMS4D") for value in environment.values()):
        raise OptimizationProcessError("worker environment refers to the private research workspace")
    return environment


def stage_is_current(receipt: Path, recipe_fingerprint: str) -> bool:
    if not receipt.is_file() or receipt.is_symlink():
        return False
    try:
        document = json.loads(receipt.read_text(encoding="utf-8"))
        claimed = document.pop("receipt_payload_sha256")
        if claimed != fingerprint(document):
            return False
        if document.get("recipe_fingerprint") != recipe_fingerprint:
            return False
        for record in document.get("outputs", []):
            path = Path(record["path"])
            if (
                not path.is_file()
                or path.is_symlink()
                or path.stat().st_size != record["size_bytes"]
                or sha256(path) != record["sha256"]
            ):
                return False
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return False
    return True


def publish_stage_receipt(
    *,
    receipt: Path,
    stage_id: str,
    recipe_fingerprint: str,
    outputs: Sequence[Path],
    processes: Sequence[Mapping[str, Any]],
) -> None:
    output_records = []
    for path in outputs:
        if not path.is_file() or path.is_symlink():
            raise OptimizationProcessError(f"missing stage output: {path}")
        output_records.append(
            {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    document = {
        "schema_version": 1,
        "kind": "emms.native-optimization-stage-receipt",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage_id": stage_id,
        "recipe_fingerprint": recipe_fingerprint,
        "outputs": output_records,
        "processes": list(processes),
        "legacy_paths_opened": 0,
        "network_fallback": False,
    }
    document["receipt_payload_sha256"] = fingerprint(document)
    encoded = (
        json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    write_exclusive(receipt, encoded)


def build_optimization_environment(
    context: OptimizationContext,
    *,
    run_id: str,
    gpu: int,
) -> dict[str, str]:
    """Translate a frozen recipe and case into explicit process bindings."""

    inputs = context.inputs
    paths = context.paths
    bindings = {
        "EMMS_RANDOM_SEED": str(context.recipe.random_seed),
        "GSEDIT_HUMAN_CKPT": inputs.checkpoint,
        "GSEDIT_SOURCE_PATH": inputs.source_scene,
        "GSEDIT_FLAME_MOTION_SOURCE_DIR": inputs.flame_motion_source,
        "GSEDIT_TEXTURE_OBJ": inputs.target_obj,
        "GSEDIT_TEMPLATE_OBJ": inputs.target_template,
        "GSEDIT_FRONT_GT": inputs.target_front,
        "GSEDIT_VHAP_CANONICAL_FLAME_PARAM": inputs.target_param,
        "GSEDIT_ROUTE_DIR": inputs.route_dir,
    }
    return build_environment(
        run_id=run_id,
        gpu=gpu,
        output_root=paths.root,
        bindings=bindings,
    )
