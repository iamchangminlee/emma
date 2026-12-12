"""Build per-Gaussian editability maps from the avatar and fitted target."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from emma.optimization.settings import PAPER_SETTINGS, SOURCE_PRIORS
from emma.paths import (
    EMMS_CACHE_ROOT,
    EMMS_DATA_ROOT,
    EMMS_FINAL_PREFIX,
    EMMS_SOURCE_ROOT,
)
from emma.pipeline.inputs import EditPlan, RECIPE_ID, Supervision
from emma.runtime.dependency_lock import LOCK_PATH
from emma.runtime.integrity import IntegrityError, verified_document, fingerprint, write_exclusive
from emma.runtime.gpu import SCIENTIFIC_RUNTIME, worker_environment
from emma.runtime.release import SOURCE, source_fingerprint
from emma.runtime.seeded_python import run_worker
from emma.runtime.integrity import sha256_file as _sha256

GA_ROOT = SCIENTIFIC_RUNTIME / "third_party" / "GaussianAvatar-Editor"
PYTHON = EMMS_FINAL_PREFIX / "bin" / "python"
ENVIRONMENT_RUNTIME = PYTHON.resolve().parents[1]
FINAL_MAPS = (
    "tgt_geo", "tgt_app", "src_pres", "surf_cover", "uncertain_region",
    "hair2skin", "subdivision_geometry",
)
# Map construction owns algorithms/editability. Fitting controls live under morphing.
MAP_DEPENDENCIES = (
    "pipeline/editability.py",
    "runtime/gpu.py",
    "runtime/environments.py",
    "rendering/multiview.py",
    "algorithms/morphing/optimizer/rig/checkpoint.py",
    "algorithms/morphing/optimizer/views/cameras.py",
    "external/gaussian_avatar.py",
    "rendering/camera_geometry.py",
    "rendering/flame.py",
    "rendering/model.py",
    "runtime/seeded_python.py",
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
        or version not in (1, 2, 3, 4)
    ):
        raise MapError(f"native map manifest contract mismatch: {path}")
    if version == 1 and (
        document.get("legacy_paths_opened") != 0 or document.get("network_fallback") is not False
    ):
        raise MapError(f"legacy map manifest contract mismatch: {path}")
    outputs = document.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise MapError("native map manifest has no outputs")
    if version >= 2:
        layout = document.get("paths")
        if layout != {"route": str(path.parent / "route"), "distribution_dir": str(path.parent / "source-distribution")}:
            raise MapError(f"unexpected map locations in {path}")
        expected = {
            *(str(path.parent / "route" / f"gaussian_{name}.npy") for name in FINAL_MAPS),
            *(str(path.parent / "source-distribution" / name) for name in SOURCE_PRIORS.values()),
        }
        if version < 4:
            expected.add(str(path.parent / "route" / "gaussian_hair.npy"))
        if version == 2:
            # Previous exports also authenticated two unused low-opacity risk maps.
            expected.update(str(path.parent / "source-distribution" / name) for name in (
                "source_bright_low_op_risk.npy", "source_gray_low_op_risk.npy",
            ))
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


def compute_editability_maps(paths: dict[str, Path]) -> None:
    """Measure the source before changing the one loaded avatar to the target identity."""
    from emma.algorithms.editability.hair import load_hair_parser, source_hair, target_hair
    from emma.algorithms.editability.materials import source_materials
    from emma.algorithms.editability.routes.build import initial_maps, neutral_meshes
    from emma.algorithms.editability.routes.refine import refine_maps
    from emma.rendering.model import load_gaussian_model

    avatar, scene = load_gaussian_model(
        checkpoint=paths["checkpoint"], source_path=paths["scene"],
        out_dir=paths["route"].parent, separate_splits=True,
    )
    avatar.select_mesh_by_timestep(0)
    parser = load_hair_parser(paths["parser"])
    materials = source_materials(avatar, paths["distribution_dir"])
    source = source_hair(avatar, scene, materials, parser, PAPER_SETTINGS.camera.camera_ids)

    source_vertices, target_vertices, faces = neutral_meshes(avatar, paths["target_param"])
    initial = initial_maps(source_vertices, target_vertices, faces, materials)
    target = target_hair(avatar, scene, paths["target_front"], paths["camera"], paths["target_obj"], parser)
    refine_maps(initial, source, target, paths["route"])


def _map_producer(plan: EditPlan) -> dict[str, Any]:
    modules = (SOURCE / "algorithms/editability").rglob("*.py")
    sources = [path.relative_to(SOURCE).as_posix() for path in modules]
    return {
        "source_sha256": source_fingerprint([*sources, *MAP_DEPENDENCIES]),
        "random_seed": PAPER_SETTINGS.random_seed,
        "source_priors": SOURCE_PRIORS,
        "camera_ids": PAPER_SETTINGS.camera.camera_ids,
        "preprocess_manifest_sha256": _sha256(plan.preprocess_manifest),
        "runtime_lock_sha256": _sha256(LOCK_PATH),
        "core_profile_sha256": _sha256(EMMS_SOURCE_ROOT / "environment/linux/core.json"),
    }


def build_editability_maps(plan: EditPlan, target: Supervision, *, gpu: int) -> Path:
    import numpy as np

    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise MapError("gpu must be a non-negative integer")

    run_id = plan.supervision_id
    root = plan.map_root
    manifest = root / "map_manifest.json"
    producer = _map_producer(plan)
    if run_id != plan.run_id or os.path.lexists(root):
        if root.is_symlink() or not manifest.is_file() or manifest.is_symlink():
            raise MapError(f"incomplete or unsafe editability maps at {root}. Use a fresh --run-id.")
        existing = verify_map_manifest(manifest, run_id=run_id, recipe_id=plan.recipe_id)
        if existing.get("producer") != producer:
            raise MapError(
                "editability maps were generated with different or unrecorded code, settings, or inputs. "
                "Use a fresh --run-id to fit again, or --reexport to export a completed avatar."
            )
        print(f"[EMMA-RUN] stage=map status=resume path={manifest}", flush=True)
        return manifest

    case = plan.case
    paths = {
        "checkpoint": plan.inputs.source_checkpoint,
        "scene": plan.inputs.source_scene,
        "camera": plan.inputs.training_camera,
        "target_front": target.front,
        "target_param": target.flame,
        "target_obj": target.mesh,
        "parser": _parser_snapshot(plan.inputs.face_parser_model),
        "distribution_dir": root / "source-distribution",
        "route": root / "route",
    }
    root.mkdir(parents=True, exist_ok=False)
    environment = _environment(run_id=run_id, gpu=gpu)
    environment["EMMA_MAP_INPUTS"] = json.dumps({name: str(path) for name, path in paths.items()})
    process = run_worker(
        "MAP", "editability", [PYTHON, "-m", "emma.pipeline.editability"], python=PYTHON,
        cwd=GA_ROOT, environment=environment, log_root=root / "_logs", timeout=3600,
    )
    route = paths["route"]
    outputs = []
    for path in (
        *(route / f"gaussian_{name}.npy" for name in FINAL_MAPS),
        *(paths["distribution_dir"] / filename for filename in SOURCE_PRIORS.values()),
    ):
        if path.is_symlink() or not path.is_file():
            raise MapError(f"required map output is missing: {path}")
        outputs.append({"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)})
    if _map_producer(plan) != producer:
        raise MapError("editability map code, settings, or inputs changed during generation. Use a fresh --run-id.")
    _write_manifest(manifest, {
        "schema_version": 4,
        "kind": "emms.native-headonly-map",
        "status": "completed",
        "case": case.to_dict(),
        "run_id": run_id,
        "recipe_id": plan.recipe_id,
        "preprocess_manifest": str(plan.preprocess_manifest),
        "preprocess_manifest_sha256": producer["preprocess_manifest_sha256"],
        "producer": producer,
        "gaussian_count": int(np.load(route / "gaussian_tgt_geo.npy", mmap_mode="r").size),
        "paths": {"route": str(route), "distribution_dir": str(paths["distribution_dir"])},
        "stages": [process],
        "outputs": outputs,
    })
    print(f"[EMMA-RUN] stage=map status=ok manifest={manifest}", flush=True)
    return manifest


if __name__ == "__main__":
    inputs = json.loads(os.environ["EMMA_MAP_INPUTS"])
    compute_editability_maps({key: Path(value) for key, value in inputs.items()})
