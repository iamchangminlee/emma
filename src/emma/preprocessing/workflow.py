"""Target PNG to the authenticated textured-mesh handoff used by EMMS.

The workflow is intentionally an explicit, fixed-order graph.  It does not
discover recipes from old shell scripts and never writes outside the EMMS
source/data roots.  Stage receipts make an interrupted run resumable while the
final manifest is the only handoff accepted by map construction.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from emma.inputs.files import InputContractError, verify_detached_records
from emma.pipeline.inputs import (
    EditPlan,
)
from emma.preprocessing import commands
from emma.preprocessing.context import (
    TargetPreprocessContext,
    load_target_preprocess_context,
)
from emma.preprocessing.landmark_alignment import run_landmark_alignment
from emma.preprocessing.process import (
    PYTHON,
    build_environment,
    build_flux2_environment,
    build_ga_environment,
    build_vhap_environment,
    run_process,
)
from emma.runtime.environments import Environment, verify_environment
from emma.runtime.integrity import fingerprint, write_exclusive
from emma.runtime.integrity import sha256_file as _sha256


class TargetPreprocessError(RuntimeError):
    """Raised when a target-preprocess stage or its receipt is invalid."""


def _artifact(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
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


def _verify_stage_receipt(
    path: Path,
    *,
    stage_id: str,
    recipe_fingerprint: str,
    preprocess_asset_tree_sha256: str,
    vhap_runtime: Path,
    vhap_nvdiffrast_runtime: Path,
    runtime_bindings: Mapping[str, str],
) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise TargetPreprocessError(f"unsafe stage receipt: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    claimed = document.pop("receipt_payload_sha256", None)
    if claimed != fingerprint(document):
        raise TargetPreprocessError(f"stage receipt fingerprint mismatch: {path}")
    if (
        document.get("kind") != "emms.target-preprocess-stage"
        or document.get("status") != "completed"
        or document.get("stage_id") != stage_id
        or document.get("recipe_fingerprint") != recipe_fingerprint
        or document.get("preprocess_asset_tree_sha256")
        != preprocess_asset_tree_sha256
        or document.get("vhap_runtime") != str(vhap_runtime)
        or document.get("vhap_nvdiffrast_runtime")
        != str(vhap_nvdiffrast_runtime)
        or document.get("runtime_bindings", {}) != dict(runtime_bindings)
    ):
        raise TargetPreprocessError(f"stage receipt contract mismatch: {path}")
    for expected in document.get("outputs", []):
        if _artifact(Path(expected["path"])) != expected:
            raise TargetPreprocessError(
                f"stage output identity mismatch: {expected.get('path')}"
            )
    document["receipt_payload_sha256"] = claimed
    return document


def _publish_stage(
    context: TargetPreprocessContext,
    stage_id: str,
    outputs: Sequence[Path],
    execute: Callable[[], dict[str, Any]],
    *,
    runtime_bindings: Mapping[str, str] | None = None,
) -> Path:
    bindings = dict(runtime_bindings or {})
    receipt = context.paths.receipts / f"{stage_id}.json"
    if os.path.lexists(receipt):
        document = _verify_stage_receipt(
            receipt,
            stage_id=stage_id,
            recipe_fingerprint=context.recipe.fingerprint,
            preprocess_asset_tree_sha256=context.assets.tree_sha256,
            vhap_runtime=context.assets.vhap_runtime,
            vhap_nvdiffrast_runtime=context.assets.vhap_nvdiffrast_root,
            runtime_bindings=bindings,
        )
        if document.get("schema_version") == 2:
            recorded = [Path(record["path"]) for record in document["outputs"]]
            # Earlier releases included these unused files in authenticated receipts.
            previous = {
                "06-raw-render-check": (outputs[0].parent / "summary.json", *outputs),
                "19-inward-release-masks": (*outputs, outputs[0].parent / "released_clean_boundary_band.png"),
            }.get(stage_id)
            if tuple(recorded) not in (tuple(outputs), previous):
                raise TargetPreprocessError(f"stage output inventory mismatch: {receipt}")
        for path in outputs:
            if not path.is_file() or path.is_symlink():
                raise TargetPreprocessError(f"missing or unsafe preprocess output: {path}")
        print(f"[EMMA-PREPROCESS] stage={stage_id} status=resume", flush=True)
        return receipt
    process_record = execute()
    output_records = [_artifact(path) for path in outputs]
    payload = {
        "schema_version": 2,
        "kind": "emms.target-preprocess-stage",
        "status": "completed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage_id": stage_id,
        "case": context.plan.case.to_dict(),
        "run_id": context.plan.run_id,
        "recipe_id": context.recipe.recipe_id,
        "recipe_fingerprint": context.recipe.fingerprint,
        "preprocess_asset_tree_sha256": context.assets.tree_sha256,
        "vhap_runtime": str(context.assets.vhap_runtime),
        "vhap_nvdiffrast_runtime": str(context.assets.vhap_nvdiffrast_root),
        "runtime_bindings": bindings,
        "process": process_record,
        "outputs": output_records,
        "network_fallback": False,
        "legacy_paths_opened": 0,
    }
    _write_json_exclusive(receipt, payload, "receipt_payload_sha256")
    return receipt


def _command_stage(
    context: TargetPreprocessContext,
    environment: dict[str, str],
    stage_id: str,
    argv: Sequence[str | Path],
    outputs: Sequence[Path],
    *,
    timeout: int = 7200,
    cwd: Path | None = None,
    runtime_bindings: Mapping[str, str] | None = None,
    python: Path = PYTHON,
) -> Path:
    return _publish_stage(
        context,
        stage_id,
        outputs,
        lambda: run_process(
            stage_id,
            argv,
            environment=environment,
            log_root=context.paths.logs,
            **({"cwd": cwd} if cwd is not None else {}),
            timeout=timeout,
            python=python,
        ),
        runtime_bindings=runtime_bindings,
    )


def _action_stage(
    context: TargetPreprocessContext,
    stage_id: str,
    outputs: Sequence[Path],
    action: Callable[[], None],
) -> Path:
    def execute() -> dict[str, Any]:
        action()
        return {"kind": "in-process", "action": stage_id, "returncode": 0}

    return _publish_stage(context, stage_id, outputs, execute)


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _views(directory: Path, *, start: int = 0) -> tuple[Path, ...]:
    return tuple(directory / f"00000_{index:02d}.png" for index in range(start, 17))


def _check_views(directory: Path) -> None:
    if set(directory.glob("00000_*.png")) != set(_views(directory)):
        raise TargetPreprocessError(f"expected exactly 17 numbered views in {directory}")


def _write_camera_motion(context: TargetPreprocessContext) -> None:
    """Use the calibrated source pose for side views and a zero pose for the front."""
    paths = context.paths
    with np.load(paths.source_full_motion, allow_pickle=False) as exported:
        side = dict(exported)
    for field in ("jaw_pose", "eyes_pose", "expr"):
        side[field] = np.zeros_like(side[field])
    front = dict(side)
    for field in ("translation", "rotation", "neck_pose"):
        front[field] = np.zeros_like(front[field])
    for path, motion in [(paths.source_neutral_motion, front), (paths.source_side_motion, side)]:
        if os.path.lexists(path):
            # An interrupted run from an older release may already have these files.
            _artifact(path)
            with np.load(path, allow_pickle=False) as saved:
                if set(saved.files) != motion.keys() or any(
                    saved[name].dtype != value.dtype or not np.array_equal(saved[name], value)
                    for name, value in motion.items()
                ):
                    raise TargetPreprocessError(f"existing camera motion differs: {path}")
        else:
            with path.open("xb") as stream:
                np.savez(stream, **motion)


def _generated_records(context: TargetPreprocessContext) -> list[dict[str, Any]]:
    case = context.plan.case
    prefix = f"{case.identity}/{case.style}/{case.variant}"
    logical: tuple[tuple[str, str, Path], ...] = (
        (f"handoff/{prefix}/consensus_blended_texture.png", "generated_target_texture", context.paths.final_texture_image),
        (f"handoff/{prefix}/consensus_texture_mesh.mtl", "generated_target_material", context.paths.final_mtl),
        (f"handoff/{prefix}/consensus_texture_mesh.obj", "generated_target_mesh", context.paths.final_obj),
        (f"handoff/{prefix}/front_lmk_aligned_to_ga_mesh.png", "generated_target_front", context.paths.final_front),
        (f"handoff/{prefix}/ga_front_refit_shape_static.npz", "generated_target_flame", context.paths.final_param),
        (
            f"handoff/{prefix}/front_reliable_protect_mask.png",
            "generated_front_reliable_protect_mask",
            context.paths.final_steps[5] / "core_clean_front_protect_mask.png",
        ),
        (f"map_prerequisites/{prefix}/source_neutral_motion.npz", "generated_source_neutral_motion", context.paths.source_neutral_motion),
        (f"map_prerequisites/{prefix}/source_side_motion.npz", "generated_source_side_motion", context.paths.source_side_motion),
        (f"map_prerequisites/{prefix}/target_template.obj", "generated_target_template", context.paths.raw_target_template),
    )
    records: list[dict[str, Any]] = []
    for logical_path, role, path in logical:
        record = _artifact(path)
        records.append(
            {
                "logical_path": logical_path,
                "logical_role": role,
                "artifact_type": "regular_file",
                **record,
            }
        )
    return records


def _run_graph(
    context: TargetPreprocessContext, *, gpu: int, ga_runtime: Environment,
    vhap_python_runtime: Environment, flux_runtime: Environment,
) -> list[Path]:
    paths = context.paths
    steps = paths.final_steps
    environment = build_environment(
        run_id=context.plan.run_id,
        gpu=gpu,
        assets=context.assets,
    )
    ga_environment = build_ga_environment(environment, runtime=ga_runtime)
    vhap_environment = build_vhap_environment(
        environment, runtime=vhap_python_runtime
    )
    flux_environment = build_flux2_environment(
        environment, runtime=flux_runtime
    )
    receipts: list[Path] = []
    ga_bindings = {
        "ga_preprocess_runtime": str(ga_runtime.root),
        "ga_preprocess_runtime_manifest_sha256": ga_runtime.manifest_sha256,
    }

    def command(
        stage: str,
        argv: Sequence[str | Path],
        outputs: Sequence[Path],
        timeout: int = 7200,
        cwd: Path | None = None,
    ) -> None:
        selected_argv = [ga_runtime.python, *list(argv)[1:]]
        receipts.append(
            _command_stage(
                context,
                ga_environment,
                stage,
                selected_argv,
                outputs,
                timeout=timeout,
                cwd=cwd,
                runtime_bindings=ga_bindings,
                python=ga_runtime.python,
            )
        )

    action = lambda stage, outputs, function: receipts.append(
        _action_stage(context, stage, outputs, function)
    )

    command("01-depth-normal", commands.depth_normal(context), (
        paths.depth_normal / "depth.png",
        paths.depth_normal / "depth_mask.png",
        paths.depth_normal / "dsine_normal.npy",
    ))
    command("03-source-full-motion", commands.source_init(context), (paths.source_full_motion,))
    action(
        "04-camera-motion", (paths.source_neutral_motion, paths.source_side_motion),
        lambda: _write_camera_motion(context),
    )
    vhap_bindings = {
        "vhap_preprocess_runtime": str(vhap_python_runtime.root),
        "vhap_preprocess_runtime_manifest_sha256": (
            vhap_python_runtime.manifest_sha256
        ),
    }
    vhap_command = commands.vhap(context, python=vhap_python_runtime.python)
    receipts.append(
        _command_stage(
            context,
            vhap_environment,
            "05-vhap",
            [vhap_python_runtime.python, *vhap_command[1:]],
            (
                paths.vhap_results
                / f"{context.plan.case.identity}_{context.plan.case.style}_{context.plan.case.variant}"
                / "flame"
                / "tracked_flame_params_30.npz",
            ),
            timeout=14_400,
            cwd=context.assets.vhap_runtime,
            runtime_bindings=vhap_bindings,
            python=vhap_python_runtime.python,
        )
    )
    _artifact(paths.raw_target_template)
    command("06-raw-render-check", commands.render_alignment_front(
        context, textured_obj=paths.raw_target_template
    ), (
        paths.raw_compare / "bound_mesh_alpha_00.png",
        paths.raw_compare / "mesh_texture_render_00.png",
    ))
    command("07-silhouette-align", commands.silhouette_align(context), (
        paths.silhouette_align / "front_style_synthfront_shape_static_aligned_headonly.png",
        paths.silhouette_align / "summary.json",
    ))
    receipts.append(
        _publish_stage(
            context,
            "09-landmark-align",
            (
                paths.final_front,
                paths.landmark_align / "summary.json",
            ),
            lambda: run_landmark_alignment(
                context,
                environment=vhap_environment,
                python=vhap_python_runtime.python,
            ),
            runtime_bindings=vhap_bindings,
        )
    )
    command("10-warp-depth-normal", commands.warp_depth_normal(context), (
        paths.aligned_depth_normal / "depth.png",
        paths.aligned_depth_normal / "depth_mask.png",
        paths.aligned_depth_normal / "dsine_normal.npy",
    ))
    command("11-mesh-first-refit", commands.mesh_first(
        context, textured_obj=paths.raw_target_template
    ), (
        paths.mesh_first / "ga_front_refit_mesh.obj",
        paths.mesh_first / "ga_front_refit_shape_static.npz",
        paths.mesh_first / "ga_front_refit_texture.png",
    ), timeout=14_400)
    front_target = steps[0] / "00000_00.png"
    action("12-copy-front-target", (front_target,), lambda: _copy(paths.final_front, front_target))
    command("13-dense-front-projection", commands.dense_front_projection(context), (
        steps[1] / "consensus_texture_mesh.obj",
        steps[1] / "consensus_blended_texture.png",
    ))
    command("14-prepare-dense-front", commands.prepare_dense_front(context), (
        steps[1] / "dense_front_projection_mesh.obj",
        steps[1] / "dense_front_coverage_mask.png",
    ))
    command("15-dense-front-refit", commands.dense_front_refit(context), (
        steps[2] / "ga_front_refit_mesh.obj",
        steps[2] / "ga_front_refit_shape_static.npz",
        steps[2] / "ga_front_refit_texture.png",
    ), timeout=14_400)
    reference_views = steps[3] / "with_front_reference"
    command("16-base-render-reference", commands.render_mesh(
        context,
        aligned_obj=steps[2] / "ga_front_refit_mesh.obj",
        target_param=steps[2] / "ga_front_refit_shape_static.npz",
        texture_obj=steps[2] / "ga_front_refit_mesh.obj",
        output_dir=reference_views,
        use_front_reference=True,
    ), _views(reference_views))
    _check_views(reference_views)
    command("18-clean-front-mask", commands.clean_front_mask(context), (
        steps[4] / "clean_front_region_mask.png",
        steps[4] / "outside_clean_front_update_mask.png",
    ))
    command("19-inward-release-masks", commands.inward_release_masks(context), (
        steps[5] / "expanded_checker_update_mask.png",
        steps[5] / "inward_release_consensus_update_w32.png",
        steps[5] / "core_clean_front_protect_mask.png",
    ))
    command("21-checker-mask", commands.checker_prepare(context), (
        steps[6] / "binary_mask_mesh.obj",
        steps[6] / "binary_mask_mesh.mtl",
        steps[6] / "binary_mask_texture.png",
    ))
    mask_render = steps[6] / "binary_mask_render_views"
    command("22-checker-mask-render", commands.render_mesh(
        context,
        aligned_obj=steps[2] / "ga_front_refit_mesh.obj",
        target_param=steps[2] / "ga_front_refit_shape_static.npz",
        texture_obj=steps[6] / "binary_mask_mesh.obj",
        output_dir=mask_render,
        use_front_reference=False,
    ), (*_views(mask_render, start=1), *_views(mask_render / "_mesh_alpha", start=1)))
    _check_views(mask_render)
    checker_views = steps[6] / "overlay_input_views"
    command("23-checker-compose", commands.checker_compose(context), _views(checker_views))
    _check_views(checker_views)
    offload = os.environ.get("EMMA_FLUX_OFFLOAD", "model")
    if offload not in {"model", "sequential"}:
        raise TargetPreprocessError("EMMA_FLUX_OFFLOAD must be model or sequential")
    receipts.append(_command_stage(
        context,
        flux_environment,
        "25-flux2-completion",
        commands.flux2(context, python=flux_runtime.python, sequential_offload=offload == "sequential"),
        _views(steps[7] / "refined_views", start=1),
        timeout=14_400,
        runtime_bindings={
            "flux2_runtime": str(flux_runtime.root),
            "flux2_runtime_manifest_sha256": flux_runtime.manifest_sha256,
            "flux2_weight_loading": "safetensors-mmap",
            **({"offload": offload} if offload == "sequential" else {}),
        },
        python=flux_runtime.python,
    ))
    refined_front = steps[7] / "refined_views" / "00000_00.png"
    action("26-restore-fixed-front", (refined_front,), lambda: _copy(
        paths.final_front, refined_front
    ))
    _check_views(refined_front.parent)
    command("27-final-consensus", commands.final_consensus(context), (
        paths.final_obj,
        paths.final_mtl,
        paths.final_texture_image,
    ), timeout=14_400)
    return receipts


def run_target_preprocess(plan: EditPlan, *, gpu: int = 0) -> Path:
    """Execute or resume the exact target-to-handoff graph for one case."""

    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise TargetPreprocessError("gpu must be a non-negative integer")
    context = load_target_preprocess_context(plan)
    ga_runtime = verify_environment("ga")
    vhap_runtime = verify_environment("vhap")
    flux2_runtime = verify_environment("flux")
    paths = context.paths
    if os.path.lexists(paths.manifest):
        raise TargetPreprocessError(f"preprocess manifest already exists: {paths.manifest}")
    for directory in (paths.root, paths.logs, paths.receipts):
        if os.path.lexists(directory):
            if not directory.is_dir() or directory.is_symlink():
                raise TargetPreprocessError(f"unsafe preprocess directory: {directory}")
        else:
            directory.mkdir(parents=True)

    try:
        input_integrity = verify_detached_records(
            plan.input_bundle.manifest,
            tuple(record["logical_path"] for record in plan.records),
            expected_manifest_sha256=plan.input_bundle.manifest_sha256,
        )
    except InputContractError as error:
        raise TargetPreprocessError(f"detached input verification failed: {error}") from error
    if not input_integrity["valid"]:
        raise TargetPreprocessError(
            f"detached input verification failed: {input_integrity['errors']}"
        )

    receipts = _run_graph(context, gpu=gpu, ga_runtime=ga_runtime,
                          vhap_python_runtime=vhap_runtime, flux_runtime=flux2_runtime)
    generated = _generated_records(context)
    payload = plan.to_dict()
    payload.update(
        {
            "kind": "emms.target-preprocess-handoff",
            "status": "completed",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "preprocess_recipe_id": context.recipe.recipe_id,
            "recipe_fingerprint": context.recipe.fingerprint,
            "input_bundle": {
                "manifest": str(plan.input_bundle.manifest),
                "manifest_sha256": plan.input_bundle.manifest_sha256,
                "payload_root": str(plan.input_bundle.payload_root),
            },
            "input_integrity": input_integrity,
            "generated_records": generated,
            "preprocess_stage_layout": 3,
            "stage_receipts": [_artifact(path) for path in receipts],
            "preprocess_assets": {
                "root": str(context.assets.root),
                "tree_sha256": context.assets.tree_sha256,
                "vhap_runtime": str(context.assets.vhap_runtime),
            },
            "ga_preprocess_runtime": {
                "root": str(ga_runtime.root),
                "manifest_sha256": ga_runtime.manifest_sha256,
            },
            "vhap_preprocess_runtime": {
                "root": str(vhap_runtime.root),
                "manifest_sha256": vhap_runtime.manifest_sha256,
            },
            "flux2_runtime": {
                "root": str(flux2_runtime.root),
                "manifest_sha256": flux2_runtime.manifest_sha256,
            },
            "network_fallback": False,
            "legacy_paths_opened": 0,
        }
    )
    _write_json_exclusive(paths.manifest, payload, "manifest_payload_sha256")
    print(f"[EMMA-PREPROCESS] status=completed manifest={paths.manifest}", flush=True)
    return paths.manifest


__all__ = ["TargetPreprocessError", "run_target_preprocess"]
