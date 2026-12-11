"""Build per-Gaussian editability maps from the avatar and fitted target."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from emma.optimization.settings import PAPER_SETTINGS, SOURCE_PRIORS, execution_cache_run_id
from emma.paths import (
    EMMS_CACHE_ROOT,
    EMMS_DATA_ROOT,
    EMMS_FINAL_PREFIX,
)
from emma.pipeline.inputs import (
    InputError,
    EditPlan,
    plan_edit,
    prepared_record_paths,
)
from emma.pipeline.map_stages import (
    MapCommandContext,
    MapInputs,
    MapLayout,
    initial_map_commands,
    remaining_map_commands,
)
from emma.runtime.integrity import fingerprint, write_exclusive
from emma.runtime.gpu import SCIENTIFIC_RUNTIME, worker_environment
from emma.runtime.seeded_python import run_worker
from emma.runtime.integrity import sha256_file as _sha256

GA_ROOT = SCIENTIFIC_RUNTIME / "third_party" / "GaussianAvatar-Editor"
PYTHON = EMMS_FINAL_PREFIX / "bin" / "python"
ENVIRONMENT_RUNTIME = PYTHON.resolve().parents[1]


class MapError(RuntimeError):
    """Raised when the Python-native map orchestration fails closed."""


def _load_preprocess_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise MapError(f"prepared preprocess manifest is missing: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    claimed = document.pop("manifest_payload_sha256", None)
    if claimed != fingerprint(document):
        raise MapError("prepared preprocess manifest fingerprint mismatch")
    document["manifest_payload_sha256"] = claimed
    if document.get("status") != "completed":
        raise MapError("prepared preprocess handoff is incomplete")
    return document


def verify_map_manifest(
    path: Path, *, run_id: str, recipe_id: str = "emms_gpt_full_v11"
) -> dict[str, Any]:
    """Authenticate a completed map manifest and its declared outputs."""

    if not path.is_file() or path.is_symlink():
        raise MapError(f"native map manifest is missing or unsafe: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MapError(f"invalid native map manifest: {path}") from error
    claimed = document.pop("manifest_payload_sha256", None)
    if claimed != fingerprint(document):
        raise MapError(f"native map manifest fingerprint mismatch: {path}")
    expected_recipe = document.get("recipe_id", "emms_gpt_full_v11")
    if (
        document.get("kind") != "emms.native-headonly-map"
        or document.get("status") != "completed"
        or document.get("run_id") != run_id
        or expected_recipe != recipe_id
        or document.get("legacy_paths_opened") != 0
        or document.get("network_fallback") is not False
    ):
        raise MapError(f"native map manifest contract mismatch: {path}")
    outputs = document.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise MapError("native map manifest has no outputs")
    for record in outputs:
        try:
            declared = Path(str(record["path"]))
            if declared.is_symlink():
                raise MapError(f"symlinked native map output: {declared}")
            output = declared.resolve(strict=True)
            output.relative_to(EMMS_DATA_ROOT)
        except (KeyError, OSError, ValueError) as error:
            raise MapError(f"unsafe native map output record: {record}") from error
        if (
            not output.is_file()
            or output.stat().st_size != record.get("size_bytes")
            or _sha256(output) != record.get("sha256")
        ):
            raise MapError(f"native map output identity mismatch: {output}")
    document["manifest_payload_sha256"] = claimed
    return document


def _parser_snapshot(parser_root: Path) -> Path:
    revision = (parser_root / "refs" / "main").read_text(encoding="utf-8").strip()
    snapshot = parser_root / "snapshots" / revision
    for filename in ("config.json", "preprocessor_config.json", "model.safetensors"):
        if not (snapshot / filename).is_file():
            raise MapError(f"parser snapshot is incomplete: {snapshot / filename}")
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
    return {
        # The stable prefix intentionally contains only the Python launcher.
        # Build tools such as the pinned Ninja executable live beside the
        # resolved interpreter in the immutable versioned environment.
        **worker_environment(gpu, PAPER_SETTINGS.random_seed),
        "PATH": f"{ENVIRONMENT_RUNTIME / 'bin'}:/usr/bin:/bin",
        "HOME": str(cache / "home"),
        "TMPDIR": str(cache / "tmp"),
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "TORCH_HOME": str(cache / "torch"),
        "HF_HOME": str(cache / "transformers"),
        "TRANSFORMERS_CACHE": str(cache / "transformers"),
    }


def _write_manifest(path: Path, payload: dict[str, Any]) -> None:
    document = dict(payload)
    document["manifest_payload_sha256"] = fingerprint(document)
    encoded = (
        json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    write_exclusive(path, encoded)


def _build_command_context(
    plan: EditPlan,
    *,
    records: Mapping[str, Path],
    cache_run_id: str,
) -> MapCommandContext:
    case = plan.case
    prefix = f"{case.identity}/{case.style}/{case.variant}"
    parser_root = records["models/parser/jonathandinu_face_parsing"]
    inputs = MapInputs(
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
    layout = MapLayout(
        material_dir=source_asset_root / "material-labels",
        distribution_dir=source_asset_root / "distribution-prior",
        source_hair_dir=source_asset_root / "source-hair",
        mesh_render=plan.map_root / "mesh-render",
        route_raw=plan.map_root / "route-raw",
        route_distribution=plan.map_root / "route-distribution",
        route=plan.map_root / "route",
        target_hair=plan.map_root / "target-hair-overlap",
    )
    return MapCommandContext(
        style=case.style,
        python=PYTHON,
        inputs=inputs,
        layout=layout,
    )


def _run_command_graph(
    context: MapCommandContext,
    *,
    environment: Mapping[str, str],
    log_root: Path,
) -> tuple[int, list[dict[str, Any]]]:
    def run(name, argv):
        return run_worker(
            "MAP", name, argv, python=PYTHON, cwd=GA_ROOT,
            environment=environment, log_root=log_root, timeout=3600,
        )

    records = [run(name, argv) for name, argv in initial_map_commands(context)]
    # This is the same checkpoint whose cardinality the optimizer checks.
    from emma.algorithms.editability.routes.materialize import checkpoint_count

    gaussian_count = checkpoint_count(context.inputs.checkpoint)
    records.extend(
        run(name, argv)
        for name, argv in remaining_map_commands(
            context, gaussian_count=gaussian_count
        )
    )
    return gaussian_count, records


def _output_records(context: MapCommandContext) -> list[dict[str, Any]]:
    layout = context.layout
    required = (
        layout.route / "gaussian_tgt_geo.npy",
        layout.route / "gaussian_tgt_app.npy",
        layout.route / "gaussian_src_pres.npy",
        layout.route / "gaussian_surf_cover.npy",
        layout.route / "gaussian_hair.npy",
        layout.route / "gaussian_hair2skin.npy",
        *(layout.distribution_dir / name for name in SOURCE_PRIORS.values()),
    )
    records: list[dict[str, Any]] = []
    for path in required:
        if not path.is_file() or path.is_symlink():
            raise MapError(f"required map output is missing: {path}")
        records.append(
            {
                "path": str(path),
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
        )
    return records


def _manifest_payload(
    plan: EditPlan,
    *,
    run_id: str,
    gpu: int,
    gaussian_count: int,
    command_context: MapCommandContext,
    stage_records: list[dict[str, Any]],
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
            "add_splat_enabled": False,
        },
        "stages": stage_records,
        "outputs": output_records,
        "network_fallback": False,
        "legacy_paths_opened": 0,
    }
    if plan.recipe_id != "emms_gpt_full_v11":
        payload["recipe_id"] = plan.recipe_id
    return payload


def build_editability_maps(
    *, case_key: str, run_id: str, gpu: int = 0, recipe_id: str = "emms_gpt_full_v11"
) -> Path:
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise MapError("gpu must be a non-negative integer")
    try:
        plan = plan_edit(
            case_key=case_key, run_id=run_id, recipe_id=recipe_id
        )
    except InputError as error:
        raise MapError(str(error)) from error
    _load_preprocess_manifest(plan.preprocess_manifest)
    try:
        records = prepared_record_paths(plan)
    except InputError as error:
        raise MapError(str(error)) from error
    cache_run_id = execution_cache_run_id(run_id, recipe_id)
    if os.path.lexists(plan.map_root):
        raise MapError(f"map root already exists: {plan.map_root}")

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
        output_records=output_records,
    )
    _write_manifest(manifest, payload)
    verify_map_manifest(manifest, run_id=run_id, recipe_id=recipe_id)
    print(f"[EMMA-MAP] status=completed manifest={manifest}", flush=True)
    return manifest

__all__ = ["MapError", "build_editability_maps", "verify_map_manifest"]
