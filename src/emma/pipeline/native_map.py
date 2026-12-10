"""Native Python orchestration for the exact head-only compute-map recipe."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence

from emma.optimization.paper_recipe import FULL_V11_RECIPE
from emma.paths import (
    EMMA_RESOURCE_ROOT,
    EMMS_CACHE_ROOT,
    EMMS_DATA_ROOT,
    EMMS_FINAL_PREFIX,
    NETWORK_PREFIX,
)
from emma.pipeline.candidate_case import (
    CandidateCaseError,
    CandidateCasePlan,
    plan_candidate_case,
    prepared_record_paths,
)
from emma.pipeline.native_map_overrides import native_map_override_records
from emma.pipeline.native_map_commands import (
    ROUTE_QA_MAPS,
    NativeMapCommandContext,
    NativeMapInputs,
    NativeMapLayout,
    initial_map_commands,
    remaining_map_commands,
)
from emma.runtime.profile import fingerprint
from emma.optimization.paper_recipe import execution_cache_run_id
from emma.runtime.seeded_python import seeded_argv
from emma.runtime.scientific_smoke import SCIENTIFIC_RUNTIME, scientific_pythonpath


GA_ROOT = SCIENTIFIC_RUNTIME / "third_party" / "GaussianAvatar-Editor"
PYTHON = EMMS_FINAL_PREFIX / "bin" / "python"
ENVIRONMENT_RUNTIME = PYTHON.resolve().parents[1]


class NativeMapError(RuntimeError):
    """Raised when the Python-native map orchestration fails closed."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_preprocess_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise NativeMapError(f"prepared preprocess manifest is missing: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    claimed = document.pop("manifest_payload_sha256", None)
    if claimed != fingerprint(document):
        raise NativeMapError("prepared preprocess manifest fingerprint mismatch")
    document["manifest_payload_sha256"] = claimed
    if document.get("status") != "completed":
        raise NativeMapError("prepared preprocess handoff is incomplete")
    return document


def verify_native_map_manifest(
    path: Path, *, run_id: str, recipe_id: str = "emms_gpt_full_v11"
) -> dict[str, Any]:
    """Authenticate a completed map manifest and its declared outputs."""

    if not path.is_file() or path.is_symlink():
        raise NativeMapError(f"native map manifest is missing or unsafe: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise NativeMapError(f"invalid native map manifest: {path}") from error
    claimed = document.pop("manifest_payload_sha256", None)
    if claimed != fingerprint(document):
        raise NativeMapError(f"native map manifest fingerprint mismatch: {path}")
    expected_recipe = document.get("recipe_id", "emms_gpt_full_v11")
    if (
        document.get("kind") != "emms.native-headonly-map"
        or document.get("status") != "completed"
        or document.get("run_id") != run_id
        or expected_recipe != recipe_id
        or document.get("legacy_paths_opened") != 0
        or document.get("network_fallback") is not False
    ):
        raise NativeMapError(f"native map manifest contract mismatch: {path}")
    outputs = document.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise NativeMapError("native map manifest has no outputs")
    for record in outputs:
        try:
            declared = Path(str(record["path"]))
            if declared.is_symlink():
                raise NativeMapError(f"symlinked native map output: {declared}")
            output = declared.resolve(strict=True)
            output.relative_to(EMMS_DATA_ROOT)
        except (KeyError, OSError, ValueError) as error:
            raise NativeMapError(f"unsafe native map output record: {record}") from error
        if (
            not output.is_file()
            or output.stat().st_size != record.get("size_bytes")
            or _sha256(output) != record.get("sha256")
        ):
            raise NativeMapError(f"native map output identity mismatch: {output}")
    document["manifest_payload_sha256"] = claimed
    return document


def _parser_snapshot(parser_root: Path) -> Path:
    revision = (parser_root / "refs" / "main").read_text(encoding="utf-8").strip()
    snapshot = parser_root / "snapshots" / revision
    for filename in ("config.json", "preprocessor_config.json", "model.safetensors"):
        if not (snapshot / filename).is_file():
            raise NativeMapError(f"parser snapshot is incomplete: {snapshot / filename}")
    return snapshot


def _environment(*, run_id: str, gpu: int) -> dict[str, str]:
    cache = EMMS_CACHE_ROOT / run_id / "scientific"
    for directory in (
        cache,
        cache / "home",
        cache / "tmp",
        cache / "torch",
        cache / "xdg",
        cache / "transformers",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    pythonpath = scientific_pythonpath()
    return {
        # The stable prefix intentionally contains only the Python launcher.
        # Build tools such as the pinned Ninja executable live beside the
        # resolved interpreter in the immutable versioned environment.
        "PATH": f"{ENVIRONMENT_RUNTIME / 'bin'}:/usr/bin:/bin",
        "HOME": str(cache / "home"),
        "TMPDIR": str(cache / "tmp"),
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "TORCH_HOME": str(cache / "torch"),
        "HF_HOME": str(cache / "transformers"),
        "TRANSFORMERS_CACHE": str(cache / "transformers"),
        "EMMA_DATA_ROOT": str(EMMS_DATA_ROOT),
        "EMMA_RESOURCE_ROOT": str(EMMA_RESOURCE_ROOT),
        "PYTHONPATH": pythonpath,
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": str(FULL_V11_RECIPE.random_seed),
        "PYTHONDONTWRITEBYTECODE": "1",
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
    }


def _run(
    stage_id: str,
    argv: Sequence[str],
    *,
    environment: Mapping[str, str],
    log_root: Path,
) -> dict[str, Any]:
    log = log_root / f"{stage_id}.log"
    command = [str(value) for value in argv]
    effective = [*NETWORK_PREFIX, *seeded_argv(command, FULL_V11_RECIPE.random_seed)]
    print(f"[EMMA-MAP] stage={stage_id} status=running log={log}", flush=True)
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
            timeout=3600,
        )
        stream.flush()
        os.fsync(stream.fileno())
    record = {
        "stage_id": stage_id,
        "argv": command,
        "network_argv": effective,
        "returncode": completed.returncode,
        "log": str(log),
        "log_sha256": _sha256(log),
    }
    if completed.returncode:
        print(f"[EMMA-MAP] stage={stage_id} status=failed", flush=True)
        raise NativeMapError(f"map stage failed: {stage_id}; see {log}")
    print(f"[EMMA-MAP] stage={stage_id} status=ok", flush=True)
    return record


def _checkpoint_count(
    checkpoint: Path,
    *,
    environment: Mapping[str, str],
    log_root: Path,
) -> tuple[int, dict[str, Any]]:
    code = (
        "import torch,sys;"
        "p=torch.load(sys.argv[1],map_location='cpu');"
        "c=p[0] if isinstance(p,(tuple,list)) and len(p)==2 else p;"
        "x=c[1];print(int(x.shape[0]))"
    )
    log = log_root / "checkpoint-count.log"
    command = [str(PYTHON), "-c", code, str(checkpoint)]
    completed = subprocess.run(
        [*NETWORK_PREFIX, *command],
        cwd=str(GA_ROOT),
        env=dict(environment),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        close_fds=True,
        check=False,
        timeout=120,
    )
    log.write_bytes(completed.stderr)
    if completed.returncode:
        raise NativeMapError(f"checkpoint count failed; see {log}")
    try:
        count = int(completed.stdout.decode("utf-8").strip())
    except ValueError as error:
        raise NativeMapError("checkpoint count output is invalid") from error
    return count, {
        "stage_id": "checkpoint-count",
        "argv": command,
        "returncode": completed.returncode,
        "log": str(log),
        "log_sha256": _sha256(log),
        "gaussian_count": count,
    }


def _write_manifest(path: Path, payload: dict[str, Any]) -> None:
    document = dict(payload)
    document["manifest_payload_sha256"] = fingerprint(document)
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
                raise NativeMapError("short write while publishing map manifest")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _build_command_context(
    plan: CandidateCasePlan,
    *,
    records: Mapping[str, Path],
    cache_run_id: str,
) -> NativeMapCommandContext:
    case = plan.case
    prefix = f"{case.identity}/{case.style}/{case.variant}"
    parser_root = records["models/parser/jonathandinu_face_parsing"]
    inputs = NativeMapInputs(
        checkpoint=records[f"sources/{case.identity}/chkpnt600000.pth"],
        source_scene=records[f"sources/{case.identity}/scene"],
        camera=records[f"cameras/training/{case.identity}.json"],
        target_front=records[
            f"handoff/{prefix}/front_lmk_aligned_to_ga_mesh.png"
        ],
        target_param=records[f"handoff/{prefix}/ga_front_refit_shape_static.npz"],
        target_obj=records[f"handoff/{prefix}/consensus_texture_mesh.obj"],
        target_template=records[f"map_prerequisites/{prefix}/target_template.obj"],
        neutral_motion=records[
            f"map_prerequisites/{prefix}/source_neutral_motion.npz"
        ],
        side_motion=records[f"map_prerequisites/{prefix}/source_side_motion.npz"],
        parser_snapshot=_parser_snapshot(parser_root),
    )

    source_asset_root = (
        EMMS_CACHE_ROOT / cache_run_id / "source-assets" / case.identity
    )
    source_asset_root.mkdir(parents=True, exist_ok=False)
    layout = NativeMapLayout(
        material_dir=source_asset_root / "material-labels",
        distribution_dir=source_asset_root / "distribution-prior",
        source_hair_dir=source_asset_root / "source-hair",
        mesh_render=plan.map_root / "mesh-render",
        route_raw=plan.map_root / "route-raw",
        route_distribution=plan.map_root / "route-distribution",
        route=plan.map_root / "route",
        target_hair=plan.map_root / "target-hair-overlap",
        route_render=plan.map_root / "route-render",
    )
    return NativeMapCommandContext(
        style=case.style,
        python=PYTHON,
        scientific_runtime=SCIENTIFIC_RUNTIME,
        inputs=inputs,
        layout=layout,
    )


def _run_command_graph(
    context: NativeMapCommandContext,
    *,
    environment: Mapping[str, str],
    log_root: Path,
) -> tuple[int, list[dict[str, Any]]]:
    records = [
        _run(name, argv, environment=environment, log_root=log_root)
        for name, argv in initial_map_commands(context)
    ]
    gaussian_count, count_record = _checkpoint_count(
        context.inputs.checkpoint,
        environment=environment,
        log_root=log_root,
    )
    records.append(count_record)
    records.extend(
        _run(name, argv, environment=environment, log_root=log_root)
        for name, argv in remaining_map_commands(
            context, gaussian_count=gaussian_count
        )
    )
    return gaussian_count, records


def _output_records(context: NativeMapCommandContext) -> list[dict[str, Any]]:
    layout = context.layout
    required = (
        layout.route / "gaussian_tgt_geo.npy",
        layout.route / "gaussian_tgt_app.npy",
        layout.route / "gaussian_src_pres.npy",
        layout.route / "gaussian_surf_cover.npy",
        layout.route / "gaussian_hair.npy",
        layout.route / "gaussian_hair2skin.npy",
        layout.distribution_dir / "source_distribution_weight.npy",
        layout.distribution_dir / "source_opacity.npy",
        layout.distribution_dir / "source_xyz_face_residual.npy",
    )
    records: list[dict[str, Any]] = []
    for path in required:
        if not path.is_file() or path.is_symlink():
            raise NativeMapError(f"required map output is missing: {path}")
        records.append(
            {
                "path": str(path),
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
        )
    return records


def _manifest_payload(
    plan: CandidateCasePlan,
    *,
    run_id: str,
    gpu: int,
    gaussian_count: int,
    command_context: NativeMapCommandContext,
    stage_records: list[dict[str, Any]],
    native_overrides: dict[str, dict[str, Any]],
    output_records: list[dict[str, Any]],
) -> dict[str, Any]:
    layout = command_context.layout
    payload = {
        "schema_version": 1,
        "kind": "emms.native-headonly-map",
        "status": "completed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "case": plan.case.to_dict(),
        "run_id": run_id,
        "gpu": gpu,
        "scientific_runtime": str(SCIENTIFIC_RUNTIME),
        "python": str(PYTHON),
        "preprocess_manifest": str(plan.preprocess_manifest),
        "preprocess_manifest_sha256": _sha256(plan.preprocess_manifest),
        "gaussian_count": gaussian_count,
        "paths": {
            "material_dir": str(layout.material_dir),
            "distribution_dir": str(layout.distribution_dir),
            "source_hair_dir": str(layout.source_hair_dir),
            "mesh_render": str(layout.mesh_render),
            "route_raw": str(layout.route_raw),
            "route_distribution": str(layout.route_distribution),
            "route": str(layout.route),
            "target_hair": str(layout.target_hair),
            "route_render": str(layout.route_render),
        },
        "recipe_constants": {
            "camera_ids": "0-15",
            "front_id": 0,
            "ga_timestep": 0,
            "human_mesh_space": "zero",
            "tgt_app_min": 0.55,
            "support_gamma": 0.75,
            "support_gain": 1.15,
            "hair_routing_mode": "normal",
            "route_qa_maps": ROUTE_QA_MAPS,
            "add_splat_enabled": False,
        },
        "stages": stage_records,
        "native_overrides": native_overrides,
        "outputs": output_records,
        "network_fallback": False,
        "legacy_paths_opened": 0,
    }
    if plan.recipe_id != "emms_gpt_full_v11":
        payload["recipe_id"] = plan.recipe_id
    return payload


def run_native_map(
    *, case_key: str, run_id: str, gpu: int = 0, recipe_id: str = "emms_gpt_full_v11"
) -> Path:
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise NativeMapError("gpu must be a non-negative integer")
    try:
        plan = plan_candidate_case(
            case_key=case_key, run_id=run_id, recipe_id=recipe_id
        )
    except CandidateCaseError as error:
        raise NativeMapError(str(error)) from error
    _load_preprocess_manifest(plan.preprocess_manifest)
    try:
        records = prepared_record_paths(plan)
    except CandidateCaseError as error:
        raise NativeMapError(str(error)) from error
    cache_run_id = execution_cache_run_id(run_id, recipe_id)
    if os.path.lexists(plan.map_root):
        raise NativeMapError(f"map root already exists: {plan.map_root}")
    native_overrides = native_map_override_records()

    plan.map_root.mkdir(parents=True)
    log_root = plan.map_root / "_logs"
    log_root.mkdir()
    command_context = _build_command_context(
        plan, records=records, cache_run_id=cache_run_id
    )
    environment = _environment(run_id=cache_run_id, gpu=gpu)
    gaussian_count, stage_records = _run_command_graph(
        command_context, environment=environment, log_root=log_root
    )
    output_records = _output_records(command_context)

    manifest = plan.map_root / "map_manifest.json"
    payload = _manifest_payload(
        plan,
        run_id=run_id,
        gpu=gpu,
        gaussian_count=gaussian_count,
        command_context=command_context,
        stage_records=stage_records,
        native_overrides=native_overrides,
        output_records=output_records,
    )
    _write_manifest(manifest, payload)
    verify_native_map_manifest(manifest, run_id=run_id, recipe_id=recipe_id)
    print(f"[EMMA-MAP] status=completed manifest={manifest}", flush=True)
    return manifest

__all__ = ["NativeMapError", "run_native_map", "verify_native_map_manifest"]
