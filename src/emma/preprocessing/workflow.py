"""Fit the target, transfer frontal texture and complete the side views."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from emma.pipeline.inputs import EditPlan, supervision_files
from emma.preprocessing import commands
from emma.preprocessing.context import (
    TargetPreprocessContext,
    load_target_preprocess_context,
)
from emma.preprocessing.landmark_alignment import run_landmark_alignment
from emma.preprocessing.tools.prepare_dense_front_texture import prepare_dense_front
from emma.preprocessing.tools.source_motion import write_camera_motion
from emma.preprocessing.tools.uv_protection import prepare_uv_protection
from emma.preprocessing.process import Worker, build_workers
from emma.runtime.integrity import IntegrityError, fingerprint, verified_document, write_exclusive
from emma.runtime.integrity import sha256_file as _sha256


STAGE_IDS = (1, 4, 5, 6, 7, 9, 10, 11, 13, 14, 15, 18, 23, 25, 27)


class TargetPreprocessError(RuntimeError):
    """Raised when a target-preprocess stage or its receipt is invalid."""


def _artifact(path: Path) -> dict[str, Any]:
    if path.resolve() != path or not path.is_file():
        raise TargetPreprocessError(f"missing or unsafe preprocess output: {path}")
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }


def _write_json_exclusive(path: Path, payload: dict[str, Any], digest_key: str) -> None:
    document = dict(payload)
    document[digest_key] = fingerprint(document)
    encoded = (
        json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    write_exclusive(path, encoded)


def _vhap_products(paths, records) -> tuple[Path, ...]:
    """Reuse the recorded fit, never another track that happens to sort last."""
    if records is None:
        mesh = max(paths.vhap_track.glob(paths.track_pattern), default=None)
    else:
        mesh = next((Path(r["path"]) for r in records if Path(r["path"]).suffix == ".obj"), None)
    if mesh is None or not paths.is_track_mesh(mesh):
        raise TargetPreprocessError(f"Invalid fitted VHAP track under {paths.vhap_track}. Use a fresh --run-id.")
    fallback = paths.landmark_fallback if all(path.is_file() for path in paths.landmark_fallback) else ()
    return paths.tracked_parameters(mesh), paths.tracked_front, mesh, mesh.with_suffix(".mtl"), mesh.with_suffix(".jpg"), *fallback


class Stages:
    """Check a saved step or publish its verified outputs before the next step."""

    def __init__(self, context: TargetPreprocessContext):
        self.paths = context.paths
        self.receipts = []
        self.artifacts = {}
        self.identity = {
            "schema_version": 2,
            "kind": "emms.target-preprocess-stage",
            "status": "completed",
            "case": context.plan.case.key,
            "run_id": context.plan.run_id,
            "input_manifest_sha256": context.plan.input_bundle.manifest_sha256,
            "recipe_id": context.recipe.recipe_id,
            "producer_sha256": context.producer,
            "recipe_fingerprint": context.recipe.fingerprint,
            "preprocess_asset_tree_sha256": context.assets.tree_sha256,
            "vhap_runtime": str(context.assets.vhap_runtime),
            "vhap_nvdiffrast_runtime": str(context.assets.vhap_nvdiffrast_root),
        }

    def run(self, stage_id, outputs, execute, *, bindings=None):
        """Only VHAP discovers paths at runtime. Other steps declare every output up front."""
        receipt = self.paths.receipts / f"{stage_id}.json"
        # A regenerated upstream step invalidates any old downstream results.
        expected = dict(self.identity, stage_id=stage_id, runtime_bindings=bindings or {},
                        previous_receipt_sha256=self.receipts[-1]["sha256"] if self.receipts else None)
        if os.path.lexists(receipt):
            try:
                document = verified_document(receipt, "receipt_payload_sha256")
                if any(key not in document or document[key] != value for key, value in expected.items()):
                    raise TargetPreprocessError(f"Stage receipt mismatch: {receipt}. Use a fresh --run-id.")
                records = document["outputs"]
                files = outputs(records) if callable(outputs) else outputs
                if [record["path"] for record in records] != list(map(str, files)):
                    raise TargetPreprocessError(f"Stage output inventory mismatch: {receipt}. Use a fresh --run-id.")
                for path, record in zip(files, records, strict=True):
                    if _artifact(path) != record:
                        raise TargetPreprocessError(f"Stage output changed: {path}. Use a fresh --run-id.")
            except (IntegrityError, KeyError, TypeError, ValueError, IndexError) as error:
                raise TargetPreprocessError(f"Invalid stage receipt: {receipt}. Use a fresh --run-id.") from error
            print(f"[EMMA-PREPROCESS] stage={stage_id} status=resume", flush=True)
        else:
            if not callable(outputs) and any(os.path.lexists(path) or path.resolve() != path for path in outputs):
                raise TargetPreprocessError(f"Unverified output for {stage_id}. Use a fresh --run-id.")
            execute()
            files = outputs(None) if callable(outputs) else outputs
            records = [_artifact(path) for path in files]
            _write_json_exclusive(receipt, {
                **expected,
                "outputs": records,
            }, "receipt_payload_sha256")
        self.receipts.append(_artifact(receipt))
        self.artifacts.update(zip(files, records, strict=True))
        return files


def fit_and_texture(context: TargetPreprocessContext, workers: dict[str, Worker], stages: Stages, offload: str) -> None:
    """Fit and align, protect frontal texture, then complete and fuse the side views."""
    paths = context.paths
    ga, vhap, flux = workers["ga"], workers["vhap"], workers["flux"]

    def command(name, argv, outputs, *, worker=ga, timeout=7200):
        stages.run(name, outputs, lambda: worker.run(name, argv, timeout=timeout), bindings=worker.bindings)

    # Fit and align the target in the source camera.
    command("01-depth-normal", commands.depth_normal(context), (
        paths.depth_normal / "depth.png",
        paths.depth_normal / "depth_mask.png",
        paths.depth_normal / "dsine_normal.npy",
    ))
    stages.run(
        "04-camera-motion", (paths.source_neutral_motion, paths.source_side_motion),
        lambda: write_camera_motion(context),
    )

    def fit_vhap():
        if any(os.path.lexists(path) or path.resolve() != path
               for path in (paths.vhap_track, paths.vhap_tmp)):
            raise TargetPreprocessError("Unverified VHAP track. Use a fresh --run-id.")
        vhap.run("05-vhap", commands.vhap(context),
                 cwd=context.assets.vhap_runtime, timeout=14_400)

    track = stages.run("05-vhap", lambda records: _vhap_products(paths, records), fit_vhap, bindings=vhap.bindings)
    _, _, template, _, _, *fallback = track

    command("06-raw-render-check", commands.render_alignment_front(
        context, textured_obj=template
    ), (
        paths.raw_compare / "bound_mesh_alpha_00.png",
        paths.raw_compare / "mesh_texture_render_00.png",
    ))
    command("07-silhouette-align", commands.silhouette_align(context), (
        paths.aligned_silhouette,
        paths.silhouette_align / "summary.json",
    ))
    stages.run(
        "09-landmark-align", (paths.final_front, paths.landmark_align / "summary.json"),
        lambda: run_landmark_alignment(context, vhap, fallback_available=bool(fallback)),
        bindings=vhap.bindings,
    )
    command("10-warp-depth-normal", commands.warp_depth_normal(context), (
        paths.aligned_depth_normal / "depth.png",
        paths.aligned_depth_normal / "depth_mask.png",
        paths.aligned_depth_normal / "dsine_normal.npy",
    ))

    # Transfer frontal appearance and identify UV texels to protect.
    command("11-mesh-first-refit", commands.mesh_first(
        context, textured_obj=template
    ), (
        paths.final_param, paths.initial_texture,
    ), timeout=14_400)
    command("13-dense-front-projection", commands.dense_front_projection(context, template), (
        paths.projected_texture, paths.front_projection_coverage,
    ))
    stages.run("14-prepare-dense-front", (paths.dense_front_texture,), lambda: prepare_dense_front(context))
    command("15-dense-front-refit", commands.dense_front_refit(context, template), (
        paths.front_refit_texture,
    ), timeout=14_400)
    stages.run("18-uv-protection", (
        paths.protect_mask, paths.consensus_update_mask, paths.checker_texture,
    ), lambda: prepare_uv_protection(context))

    def side_views(name, argv, directory, **options):
        files = tuple(directory / f"00000_{index:02d}.png" for index in range(1, 17))
        command(name, argv, files, **options)
        if set(directory.glob("00000_*.png")) != set(files):
            raise TargetPreprocessError(f"unexpected side views in {directory}")

    side_views("23-checker-compose", commands.checker_views(context, template), paths.checker_views)
    side_views("25-flux2-completion", commands.flux2(context, offload=offload),
               paths.completed_views, worker=flux, timeout=14_400)
    command("27-final-consensus", commands.final_consensus(context, template), (
        paths.final_obj,
        paths.final_mtl,
        paths.final_texture_image,
    ), timeout=14_400)


def run_target_preprocess(plan: EditPlan, *, gpu: int = 0) -> Path:
    """Build the target supervision, resuming only verified work for this input."""

    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise TargetPreprocessError("gpu must be a non-negative integer")
    offload = os.environ.get("EMMA_FLUX_OFFLOAD", "model")
    if offload not in {"model", "sequential"}:
        raise TargetPreprocessError("EMMA_FLUX_OFFLOAD must be model or sequential")
    context = load_target_preprocess_context(plan)
    paths = context.paths
    if os.path.lexists(paths.manifest):
        raise TargetPreprocessError(f"preprocess manifest already exists: {paths.manifest}")
    for directory in (paths.root, paths.logs, paths.receipts):
        if os.path.lexists(directory):
            if not directory.is_dir() or directory.is_symlink():
                raise TargetPreprocessError(f"unsafe preprocess directory: {directory}")
        else:
            directory.mkdir(parents=True)

    workers = build_workers(context, gpu, offload)
    stages = Stages(context)
    fit_and_texture(context, workers, stages, offload)
    if context.recipe.producer(plan.case) != context.producer:
        raise TargetPreprocessError("Preprocessing code changed during fitting. Use a fresh --run-id.")

    # Publish the original stage digests. The consumer will check the files against them.
    generated = [
        dict(stages.artifacts[path], logical_path=key, logical_role=role, artifact_type="regular_file")
        for key, role, path in supervision_files(plan.case, paths).values()
    ]
    _write_json_exclusive(paths.manifest, {
        **plan.handoff_fields(),
        "preprocess_recipe_id": context.recipe.recipe_id,
        "producer_sha256": context.producer,
        "recipe_fingerprint": context.recipe.fingerprint,
        "generated_records": generated,
        "preprocess_stage_layout": 7,
        "stage_receipts": stages.receipts,
    }, "manifest_payload_sha256")
    print(f"[EMMA-PREPROCESS] status=completed manifest={paths.manifest}", flush=True)
    return paths.manifest
