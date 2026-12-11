"""Build per-Gaussian editability maps from the avatar and fitted target."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from emma.optimization.settings import PAPER_SETTINGS, SOURCE_PRIORS, execution_cache_run_id
from emma.paths import (
    EMMS_CACHE_ROOT,
    EMMS_DATA_ROOT,
    EMMS_FINAL_PREFIX,
)
from emma.pipeline.inputs import EditPlan, RECIPE_ID
from emma.runtime.integrity import IntegrityError, verified_document, fingerprint, write_exclusive
from emma.runtime.gpu import SCIENTIFIC_RUNTIME, worker_environment
from emma.runtime.seeded_python import run_worker
from emma.runtime.integrity import sha256_file as _sha256

GA_ROOT = SCIENTIFIC_RUNTIME / "third_party" / "GaussianAvatar-Editor"
PYTHON = EMMS_FINAL_PREFIX / "bin" / "python"
ENVIRONMENT_RUNTIME = PYTHON.resolve().parents[1]
FINAL_MAPS = (
    "tgt_geo", "tgt_app", "src_pres", "surf_cover", "uncertain_region",
    "hair", "hair2skin", "subdivision_geometry",
)


class MapError(RuntimeError):
    """Raised when the Python-native map orchestration fails closed."""


def verify_map_manifest(path: Path, *, run_id: str, recipe_id: str = RECIPE_ID) -> dict[str, Any]:
    """Authenticate a completed map manifest and its declared outputs."""
    try:
        document = verified_document(path, "manifest_payload_sha256")
    except IntegrityError as error:
        raise MapError(str(error)) from error
    expected_recipe = document.get("recipe_id", RECIPE_ID)
    version = document.get("schema_version")
    if (
        document.get("kind") != "emms.native-headonly-map"
        or document.get("status") != "completed"
        or document.get("run_id") != run_id
        or expected_recipe != recipe_id
        or version not in (1, 2)
    ):
        raise MapError(f"native map manifest contract mismatch: {path}")
    if version == 1 and (
        document.get("legacy_paths_opened") != 0 or document.get("network_fallback") is not False
    ):
        raise MapError(f"legacy map manifest contract mismatch: {path}")
    outputs = document.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise MapError("native map manifest has no outputs")
    if version == 2:
        layout = document.get("paths")
        if layout != {"route": str(path.parent / "route"), "distribution_dir": str(path.parent / "source-distribution")}:
            raise MapError(f"unexpected map locations in {path}")
        expected = {
            *(str(path.parent / "route" / f"gaussian_{name}.npy") for name in FINAL_MAPS),
            *(str(path.parent / "source-distribution" / name) for name in SOURCE_PRIORS.values()),
        }
        if len(outputs) != len(expected) or {item.get("path") for item in outputs} != expected:
            raise MapError(f"unexpected map inventory in {path}")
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
    return document


def _parser_snapshot(parser_root: Path) -> Path:
    revision = (parser_root / "refs" / "main").read_text(encoding="utf-8").strip()
    if re.fullmatch(r"[a-f0-9]{40}", revision) is None:
        raise MapError(f"invalid parser revision under {parser_root}")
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


def _run_stage(stage: str, paths: dict[str, Path]) -> None:
    checkpoint = paths["checkpoint"]
    scene = paths["scene"]
    materials = paths["material_dir"]
    if stage == "source-assets":
        from emma.algorithms.editability.source.materials import build_source_assets

        build_source_assets(checkpoint, scene, materials, paths["distribution_dir"])
    elif stage == "source-hair":
        from emma.algorithms.editability.source.hair import build_source_hair

        build_source_hair(checkpoint, scene, materials, paths["parser"], paths["source_hair_dir"])
    elif stage == "target-hair":
        from emma.algorithms.editability.target.hair import build_target_hair

        build_target_hair(
            checkpoint, scene, paths["target_param"], paths["target_obj"], paths["target_front"],
            paths["camera"], paths["neutral_motion"], paths["parser"], paths["target_hair"],
        )
    elif stage == "editability":
        from emma.algorithms.editability.routes.build import initial_maps
        from emma.algorithms.editability.routes.refine import refine_maps

        maps = initial_maps(checkpoint, scene, paths["target_param"], materials, paths["route"].parent)
        refine_maps(maps, paths["source_hair_dir"], paths["target_hair"], paths["route"])
    else:
        raise MapError(f"unknown editability stage: {stage}")


def build_editability_maps(plan: EditPlan, records: dict[str, Path], *, gpu: int) -> Path:
    import numpy as np

    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise MapError("gpu must be a non-negative integer")

    run_id = plan.run_id
    cache_run_id = execution_cache_run_id(run_id, plan.recipe_id)
    root = plan.map_root
    root.mkdir(parents=True, exist_ok=False)
    case = plan.case
    target = f"{case.identity}/{case.style}/{case.variant}"
    raw = f"sources/{case.identity}"
    paths = {
        "checkpoint": records[f"{raw}/chkpnt600000.pth"],
        "scene": records[f"{raw}/scene"],
        "camera": records[f"cameras/training/{case.identity}.json"],
        "target_front": records[f"handoff/{target}/front_lmk_aligned_to_ga_mesh.png"],
        "target_param": records[f"handoff/{target}/ga_front_refit_shape_static.npz"],
        "target_obj": records[f"handoff/{target}/consensus_texture_mesh.obj"],
        "neutral_motion": records[f"map_prerequisites/{target}/source_neutral_motion.npz"],
        "parser": _parser_snapshot(records["models/parser/jonathandinu_face_parsing"]),
        "material_dir": root / "source-materials",
        "distribution_dir": root / "source-distribution",
        "source_hair_dir": root / "source-hair",
        "target_hair": root / "target-hair",
        "route": root / "route",
    }
    environment = _environment(run_id=cache_run_id, gpu=gpu)
    environment["EMMA_MAP_INPUTS"] = json.dumps({name: str(path) for name, path in paths.items()})
    processes = [
        run_worker(
            "MAP", stage, [PYTHON, "-m", "emma.pipeline.editability", stage], python=PYTHON,
            cwd=GA_ROOT, environment=environment, log_root=root / "_logs", timeout=3600,
        )
        for stage in ("source-assets", "source-hair", "target-hair", "editability")
    ]
    route = paths["route"]
    outputs = []
    for path in (
        *(route / f"gaussian_{name}.npy" for name in FINAL_MAPS),
        *(paths["distribution_dir"] / filename for filename in SOURCE_PRIORS.values()),
    ):
        if path.is_symlink() or not path.is_file():
            raise MapError(f"required map output is missing: {path}")
        outputs.append({"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)})
    manifest = root / "map_manifest.json"
    _write_manifest(manifest, {
        "schema_version": 2,
        "kind": "emms.native-headonly-map",
        "status": "completed",
        "case": case.to_dict(),
        "run_id": run_id,
        "recipe_id": plan.recipe_id,
        "preprocess_manifest": str(plan.preprocess_manifest),
        "preprocess_manifest_sha256": _sha256(plan.preprocess_manifest),
        "gaussian_count": int(np.load(route / "gaussian_tgt_geo.npy", mmap_mode="r").size),
        "paths": {"route": str(route), "distribution_dir": str(paths["distribution_dir"])},
        "stages": processes,
        "outputs": outputs,
    })
    return manifest


if __name__ == "__main__":
    stage, = sys.argv[1:]
    _run_stage(stage, {key: Path(value) for key, value in json.loads(os.environ["EMMA_MAP_INPUTS"]).items()})
