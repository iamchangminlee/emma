"""Fail-closed subprocess and stage-receipt support for native optimization."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from emma.optimization.context import OptimizationContext
from emma.optimization.paper_recipe import FULL_V11_RECIPE
from emma.paths import (
    EMMA_RESOURCE_ROOT,
    EMMS_CACHE_ROOT,
    EMMS_DATA_ROOT,
    EMMS_FINAL_PREFIX,
    NETWORK_PREFIX,
)
from emma.runtime.integrity import fingerprint
from emma.runtime.scientific_smoke import SCIENTIFIC_RUNTIME, scientific_pythonpath
from emma.runtime.seeded_python import seeded_argv

PYTHON = EMMS_FINAL_PREFIX / "bin" / "python"
ENVIRONMENT_RUNTIME = PYTHON.resolve().parents[1]
GA_ROOT = SCIENTIFIC_RUNTIME / "third_party" / "GaussianAvatar-Editor"
_FORBIDDEN_RUNTIME_PREFIXES = (
    "/source/changmin/EMS4D",
    "/data/changmin/EMS4D",
    "/data2/changmin/EMS4D",
)


class OptimizationProcessError(RuntimeError):
    """Raised when an optimization process or receipt fails closed."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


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
        "PATH": f"{ENVIRONMENT_RUNTIME / 'bin'}:/usr/bin:/bin",
        "EMMA_DATA_ROOT": str(EMMS_DATA_ROOT),
        "EMMA_RESOURCE_ROOT": str(EMMA_RESOURCE_ROOT),
        "PYTHONPATH": scientific_pythonpath(),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": str(FULL_V11_RECIPE.random_seed),
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "TORCH_CUDA_ARCH_LIST": "8.6",
        "MAX_JOBS": "8",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
        "LD_LIBRARY_PATH": str(ENVIRONMENT_RUNTIME / "lib"),
        "EMS4D_ROOT": str(SCIENTIFIC_RUNTIME),
        "GA_ROOT": str(GA_ROOT),
        "GA_ENV": str(ENVIRONMENT_RUNTIME),
        "EMS4D_OUTPUT_ROOT": str(output_root),
        "OUTPUT_ROOT": str(output_root),
        "PIPELINE_MODE": "headonly",
        "ABLATION": "full",
        "ABLATION_EFFECTIVE": "full",
        "ABLATION_SOURCE_MESH_RETAINED": "0",
        "ABLATION_UNIFORM_TARGET_WEIGHTS": "0",
        "ABLATION_NO_GRADIENT_MODULATION": "0",
        "ABLATION_NO_ANIM_LOSS": "0",
        "ABLATION_DISABLE_DISTRIBUTION_KINEMATIC": "0",
        "GSEDIT_FINAL_ONLY_IO": "1",
        "GSEDIT_CACHE_MV_POSE_MESH_STATES": "1",
        "GSEDIT_CACHE_CANONICAL_TARGETS_GPU": "1",
        "EMS4D_HEADONLY_FAST": "1",
        "GSEDIT_FAST_SKIP_UNUSED_RENDER_OUTPUTS": "1",
        "GSEDIT_FAST_DEFER_MONITOR_STATS": "1",
        "GSEDIT_FAST_SKIP_ZERO_WEIGHT_PREP": "1",
        "GSEDIT_FAST_PRESERVE_POSE_CACHE_RESTORE": "1",
        "GSEDIT_FAST_SKIP_ROUTECORE_DIAGNOSTICS": "1",
        "EMS4D_FAST_SKIP_DIAGNOSTIC_IO": "1",
        "EMS4D_FAST_PROVENANCE": "1",
    }
    environment.update({key: str(value) for key, value in directories.items()})
    environment.update({key: str(value) for key, value in bindings.items()})
    _reject_legacy_paths(environment.values())
    return environment


def _reject_legacy_paths(values: Sequence[str] | Any) -> None:
    for value in values:
        text = str(value)
        if any(prefix in text for prefix in _FORBIDDEN_RUNTIME_PREFIXES):
            raise OptimizationProcessError(f"legacy runtime path rejected: {text}")


def run_command(
    stage_id: str,
    argv: Sequence[str | Path],
    *,
    environment: Mapping[str, str],
    log_root: Path,
    timeout: int = 7200,
) -> dict[str, Any]:
    command = [str(value) for value in argv]
    _reject_legacy_paths(command)
    try:
        random_seed = int(environment["EMMS_RANDOM_SEED"])
    except (KeyError, TypeError, ValueError) as error:
        raise OptimizationProcessError(
            "scientific subprocess requires an integer EMMS_RANDOM_SEED"
        ) from error
    if random_seed < 0:
        raise OptimizationProcessError("EMMS_RANDOM_SEED must be non-negative")
    if not command or Path(command[0]) != PYTHON:
        raise OptimizationProcessError(
            "scientific subprocess must use the frozen EMMS Python"
        )
    seeded_command = seeded_argv(command, random_seed)
    effective = [*NETWORK_PREFIX, *seeded_command]
    log = log_root / f"{stage_id}.log"
    if os.path.lexists(log):
        for attempt in range(1, 1000):
            candidate = log_root / f"{stage_id}.retry-{attempt:03d}.log"
            if not os.path.lexists(candidate):
                log = candidate
                break
        else:
            raise OptimizationProcessError(f"exhausted retry log names: {stage_id}")
    print(f"[EMMA-OPT] stage={stage_id} status=running log={log}", flush=True)
    with log.open("xb") as stream:
        completed = subprocess.run(
            effective,
            cwd=str(GA_ROOT),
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
        "argv": command,
        "seeded_argv": seeded_command,
        "random_seed": random_seed,
        "network_argv": effective,
        "returncode": completed.returncode,
        "log": str(log),
        "log_sha256": sha256(log),
    }
    if completed.returncode:
        print(f"[EMMA-OPT] stage={stage_id} status=failed", flush=True)
        raise OptimizationProcessError(f"optimization stage failed: {stage_id}; see {log}")
    print(f"[EMMA-OPT] stage={stage_id} status=ok", flush=True)
    return record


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
    descriptor = os.open(
        receipt,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
        0o444,
    )
    try:
        view = memoryview(encoded)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OptimizationProcessError(f"short stage-receipt write: {receipt}")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def build_optimization_environment(
    context: OptimizationContext,
    *,
    run_id: str,
    gpu: int,
) -> dict[str, str]:
    """Translate a frozen recipe and case into explicit process bindings."""

    camera = context.recipe.camera
    inputs = context.inputs
    paths = context.paths
    bindings = {
        "EMMS_RANDOM_SEED": str(context.recipe.random_seed),
        "PYTHONHASHSEED": str(context.recipe.random_seed),
        "GSEDIT_HUMAN_CKPT": inputs.checkpoint,
        "GSEDIT_SOURCE_PATH": inputs.source_scene,
        "GSEDIT_FLAME_MOTION_SOURCE_DIR": inputs.flame_motion_source,
        "GSEDIT_TEXTURE_OBJ": inputs.target_obj,
        "GSEDIT_TEMPLATE_OBJ": inputs.target_template,
        "GSEDIT_FRONT_GT": inputs.target_front,
        "GSEDIT_VHAP_CANONICAL_FLAME_PARAM": inputs.target_param,
        "AVATAR_VHAP_PARAM": inputs.target_param,
        "FRONT_RELIABLE_PROTECT_MASK": inputs.front_reliable_protect_mask,
        "GSEDIT_MAP_ROOT": context.plan.map_root,
        "GSEDIT_ROUTE_DIR": inputs.route_dir,
        "GSEDIT_BASE_ROUTE_DIR": inputs.route_dir,
        "GSEDIT_ROUTE_DISTRIBUTION_DIR": inputs.route_distribution_dir,
        "GSEDIT_HUMAN_DISTRIBUTION_PRIOR_DIR": inputs.distribution_prior_dir,
        "GSEDIT_OPTIMIZER_ROUTE_CONTROL_DIR": paths.controls_dir,
        "GSEDIT_SCALE_ROUTE_DIR": paths.scale_dir,
        "GSEDIT_MV_CAMERA_IDS": camera.camera_ids,
        "GSEDIT_MV_FRONT_CAMERA_IDS": camera.front_camera_ids,
        "GSEDIT_MV_EXTRA_FRONT_CAMERA_JSON": inputs.front_camera,
        "GSEDIT_CANONICAL_FRONT_INDICES": camera.canonical_front_indices,
        "GSEDIT_FRONT_VIEW_ID": camera.front_view_id,
        "GSEDIT_MV_VIEW_COUNT": camera.view_count,
        "GSEDIT_MV_FRONT_MOTION_NPZ": inputs.neutral_motion,
        "GSEDIT_MV_FRONT_MOTION_FIELDS": camera.motion_fields,
        "GSEDIT_MV_SIDE_MOTION_NPZ": inputs.side_motion,
        "GSEDIT_MV_SIDE_MOTION_FIELDS": camera.motion_fields,
        "ABLATION_NO_ADAPTIVE_SUBDIVISION": "0",
        "ABLATION_NO_EDITABILITY_MAPS": "0",
    }
    return build_environment(
        run_id=run_id,
        gpu=gpu,
        output_root=paths.root,
        bindings=bindings,
    )
