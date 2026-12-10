"""Target PNG to the authenticated textured-mesh handoff used by EMMS.

The workflow is intentionally an explicit, fixed-order graph.  It does not
discover recipes from old shell scripts and never writes outside the EMMS
source/data roots.  Stage receipts make an interrupted run resumable while the
final manifest is the only handoff accepted by map construction.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import shlex
from typing import Any, Callable, Mapping, Sequence

from PIL import Image

from emma.inputs import InputContractError, verify_detached_records
from emma.pipeline.candidate_case import (
    CandidateCaseError,
    CandidateCasePlan,
)
from emma.preprocessing import scientific
from emma.preprocessing.context import (
    TargetPreprocessContext,
    load_target_preprocess_context,
)
from emma.preprocessing.landmark_alignment import (
    HISTORICAL_AFFINE_POLICY as HISTORICAL_LANDMARK_AFFINE_POLICY,
    HISTORICAL_AFFINE_POLICY_SHA256 as HISTORICAL_LANDMARK_AFFINE_POLICY_SHA256,
    POLICY as LANDMARK_FALLBACK_POLICY,
    POLICY_SHA256 as LANDMARK_FALLBACK_POLICY_SHA256,
    run_landmark_alignment,
)
from emma.preprocessing.process import (
    PYTHON,
    build_environment,
    build_flux2_environment,
    build_ga_environment,
    build_vhap_environment,
    run_process,
)
from emma.runtime.captured_environment import (
    verify_flux2_runtime,
    verify_ga_preprocess_runtime,
    verify_vhap_preprocess_runtime,
)
from emma.runtime.profile import fingerprint


class TargetPreprocessError(RuntimeError):
    """Raised when a target-preprocess stage or its receipt is invalid."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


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
                raise TargetPreprocessError(f"short write: {path}")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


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
        _verify_stage_receipt(
            receipt,
            stage_id=stage_id,
            recipe_fingerprint=context.recipe.fingerprint,
            preprocess_asset_tree_sha256=context.assets.tree_sha256,
            vhap_runtime=context.assets.vhap_runtime,
            vhap_nvdiffrast_runtime=context.assets.vhap_nvdiffrast_root,
            runtime_bindings=bindings,
        )
        print(f"[EMMA-PREPROCESS] stage={stage_id} status=resume", flush=True)
        return receipt
    process_record = execute()
    output_records = [_artifact(path) for path in outputs]
    payload = {
        "schema_version": 1,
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


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def _numbered_views(directory: Path) -> tuple[Path, ...]:
    paths = tuple(directory / f"00000_{index:02d}.png" for index in range(17))
    for path in paths:
        if not path.is_file() or path.is_symlink():
            raise TargetPreprocessError(f"incomplete 17-view set: {path}")
    extras = sorted(directory.glob("00000_*.png"))
    if set(extras) != set(paths):
        raise TargetPreprocessError(f"unexpected numbered views under {directory}")
    return paths


def _zero_protect(context: TargetPreprocessContext) -> None:
    output = context.paths.final_steps[5] / "zero_checker_face_protect_mask.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (context.recipe.texture_size, context.recipe.texture_size), 0).save(
        output
    )


def _adopted_environment(context: TargetPreprocessContext) -> str:
    steps = context.paths.final_steps
    values = {
        "HEADONLY_ADOPTED_RECIPE_VERSION": (
            "headonly_adopted_target_recipe_v5_densefront_"
            "inward32_noeareye_persistentflux"
        ),
        "FINAL_TARGET_RECIPE": "headonly_final_densefront_clean_inward32_noeareye_v1",
        "FINAL_TARGET_PARAM": str(context.paths.final_param),
        "FINAL_TARGET_OBJ": str(context.paths.final_obj),
        "FINAL_TARGET_FRONT": str(context.paths.final_front),
        "FINAL_TARGET_RENDER_DIR": str(steps[9]),
        "FINAL_TARGET_COMPARE_DIR": str(steps[10]),
        "TEXTURE_REPAIR_BASE_OBJ": str(steps[2] / "ga_front_refit_mesh.obj"),
        "TEXTURE_REPAIR_BASE_TEXTURE": str(steps[2] / "ga_front_refit_texture.png"),
        "TEXTURE_TEACHER_DIR": str(steps[7] / "refined_views"),
        "FRONT_RELIABLE_PROTECT_MASK": str(
            steps[5] / "core_clean_front_protect_mask.png"
        ),
        "SOURCE_NEUTRAL_MOTION_NPZ": str(context.paths.source_neutral_motion),
        "SOURCE_SIDE_MOTION_NPZ": str(context.paths.source_side_motion),
        "SOURCE_NEUTRAL_MOTION_FIELDS": context.recipe.motion_fields,
        "SOURCE_SIDE_MOTION_FIELDS": context.recipe.motion_fields,
    }
    return "".join(f"{key}={shlex.quote(value)}\n" for key, value in values.items())


def _generated_records(context: TargetPreprocessContext) -> list[dict[str, Any]]:
    case = context.plan.case
    prefix = f"{case.identity}/{case.style}/{case.variant}"
    handoff = context.paths.final_texture / "adopted_target.env"
    logical: tuple[tuple[str, str, Path], ...] = (
        (f"handoff/{prefix}/adopted_target.env", "generated_handoff", handoff),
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


def _run_graph(context: TargetPreprocessContext, *, gpu: int, review: bool) -> list[Path]:
    paths = context.paths
    steps = paths.final_steps
    environment = build_environment(
        run_id=context.plan.run_id,
        gpu=gpu,
        assets=context.assets,
    )
    ga_runtime = verify_ga_preprocess_runtime()
    ga_environment = build_ga_environment(environment, runtime=ga_runtime)
    vhap_python_runtime = verify_vhap_preprocess_runtime()
    vhap_environment = build_vhap_environment(
        environment, runtime=vhap_python_runtime
    )
    flux_runtime = verify_flux2_runtime()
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

    command("01-depth-normal", scientific.depth_normal(context), (
        paths.depth_normal / "depth.png",
        paths.depth_normal / "depth_mask.png",
        paths.depth_normal / "dsine_normal.npy",
    ))
    command("02-source-neutral", scientific.source_init(context, copy_motion=False), (
        paths.source_neutral_motion,
        paths.source_neutral_motion.with_suffix(".summary.json"),
    ))
    command("03-source-full-motion", scientific.source_init(context, copy_motion=True), (
        paths.source_full_motion,
        paths.source_full_motion.with_suffix(".summary.json"),
    ))
    command("04-source-side-motion", scientific.neutralize_side_motion(context), (
        paths.source_side_motion,
        paths.source_side_motion.with_suffix(".summary.json"),
    ))
    vhap_bindings = {
        "vhap_preprocess_runtime": str(vhap_python_runtime.root),
        "vhap_preprocess_runtime_manifest_sha256": (
            vhap_python_runtime.manifest_sha256
        ),
    }
    vhap_command = scientific.vhap(context, python=vhap_python_runtime.python)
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
    command("06-raw-render-check", scientific.render_check(
        context, textured_obj=paths.raw_target_template
    ), (
        paths.raw_compare / "summary.json",
        paths.raw_compare / "bound_mesh_alpha_00.png",
        paths.raw_compare / "mesh_texture_render_00.png",
    ))
    command("07-silhouette-align", scientific.silhouette_align(context), (
        paths.silhouette_align / "front_style_synthfront_shape_static_aligned_headonly.png",
        paths.silhouette_align / "summary.json",
    ))
    command("08-aligned-render-check", scientific.reuse_aligned_check(context), (
        paths.aligned_compare / "summary.json",
        paths.aligned_compare / "mesh_texture_render_00.png",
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
    command("10-warp-depth-normal", scientific.warp_depth_normal(context), (
        paths.aligned_depth_normal / "depth.png",
        paths.aligned_depth_normal / "depth_mask.png",
        paths.aligned_depth_normal / "dsine_normal.npy",
    ))
    command("11-mesh-first-refit", scientific.mesh_first(
        context, textured_obj=paths.raw_target_template
    ), (
        paths.mesh_first / "ga_front_refit_mesh.obj",
        paths.mesh_first / "ga_front_refit_shape_static.npz",
        paths.mesh_first / "ga_front_refit_texture.png",
    ), timeout=14_400)
    front_target = steps[0] / "00000_00.png"
    action("12-copy-front-target", (front_target,), lambda: _copy(paths.final_front, front_target))
    command("13-dense-front-projection", scientific.dense_front_projection(context), (
        steps[1] / "consensus_texture_mesh.obj",
        steps[1] / "consensus_blended_texture.png",
    ))
    command("14-prepare-dense-front", scientific.prepare_dense_front(context), (
        steps[1] / "dense_front_projection_mesh.obj",
        steps[1] / "dense_front_coverage_mask.png",
    ))
    command("15-dense-front-refit", scientific.dense_front_refit(context), (
        steps[2] / "ga_front_refit_mesh.obj",
        steps[2] / "ga_front_refit_shape_static.npz",
        steps[2] / "ga_front_refit_texture.png",
    ), timeout=14_400)
    command("16-base-render-reference", scientific.render_mesh(
        context,
        aligned_obj=steps[2] / "ga_front_refit_mesh.obj",
        target_param=steps[2] / "ga_front_refit_shape_static.npz",
        texture_obj=steps[2] / "ga_front_refit_mesh.obj",
        output_dir=steps[3] / "with_front_reference",
        use_front_reference=True,
    ), (steps[3] / "with_front_reference" / "mesh_render_contact_sheet.png",))
    _numbered_views(steps[3] / "with_front_reference")
    command("17-base-render-actual", scientific.render_mesh(
        context,
        aligned_obj=steps[2] / "ga_front_refit_mesh.obj",
        target_param=steps[2] / "ga_front_refit_shape_static.npz",
        texture_obj=steps[2] / "ga_front_refit_mesh.obj",
        output_dir=steps[3] / "actual_mesh",
        use_front_reference=False,
    ), (steps[3] / "actual_mesh" / "mesh_render_contact_sheet.png",))
    _numbered_views(steps[3] / "actual_mesh")
    command("18-clean-front-mask", scientific.clean_front_mask(context), (
        steps[4] / "clean_front_region_mask.png",
        steps[4] / "outside_clean_front_update_mask.png",
    ))
    command("19-inward-release-masks", scientific.inward_release_masks(context), (
        steps[5] / "expanded_checker_update_mask.png",
        steps[5] / "inward_release_consensus_update_w32.png",
        steps[5] / "core_clean_front_protect_mask.png",
        steps[5] / "released_clean_boundary_band.png",
    ))
    zero_mask = steps[5] / "zero_checker_face_protect_mask.png"
    action("20-zero-checker-protect", (zero_mask,), lambda: _zero_protect(context))
    command("21-checker-mask", scientific.checker_prepare(context), (
        steps[6] / "binary_mask_mesh.obj",
        steps[6] / "binary_mask_texture.png",
        steps[6] / "checker_summary.json",
    ))
    mask_render = steps[6] / "binary_mask_render_views"
    command("22-checker-mask-render", scientific.render_mesh(
        context,
        aligned_obj=steps[2] / "ga_front_refit_mesh.obj",
        target_param=steps[2] / "ga_front_refit_shape_static.npz",
        texture_obj=steps[6] / "binary_mask_mesh.obj",
        output_dir=mask_render,
        use_front_reference=False,
    ), (mask_render / "mesh_render_contact_sheet.png",))
    _numbered_views(mask_render)
    command("23-checker-compose", scientific.checker_compose(context), (
        steps[6] / "overlay_input_views" / "checker_mask_input_contact_sheet.png",
        steps[6] / "overlay_input_views" / "checker_overlay_summary.json",
    ))
    _numbered_views(steps[6] / "overlay_input_views")
    prompt = steps[7] / "prompt.txt"
    action("24-flux2-prompt", (prompt,), lambda: _write_text(
        prompt, context.recipe.prompt(context.plan.case)
    ))
    offload = os.environ.get("EMMA_FLUX_OFFLOAD", "model")
    if offload not in {"model", "sequential"}:
        raise TargetPreprocessError("EMMA_FLUX_OFFLOAD must be model or sequential")
    receipts.append(_command_stage(
        context,
        flux_environment,
        "25-flux2-completion",
        scientific.flux2(context, python=flux_runtime.python, sequential_offload=offload == "sequential"),
        (
            steps[7] / "before_after_contact.png",
            steps[7] / "refined_views" / "00000_01.png",
        ),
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
    _numbered_views(steps[7] / "refined_views")
    command("27-final-consensus", scientific.final_consensus(context), (
        paths.final_obj,
        paths.final_mtl,
        paths.final_texture_image,
    ), timeout=14_400)
    command("28-final-render", scientific.render_mesh(
        context,
        aligned_obj=steps[2] / "ga_front_refit_mesh.obj",
        target_param=steps[2] / "ga_front_refit_shape_static.npz",
        texture_obj=paths.final_obj,
        output_dir=steps[9],
        use_front_reference=False,
    ), (steps[9] / "mesh_render_contact_sheet.png",))
    _numbered_views(steps[9])
    if review:
        command("29-invariance-review", scientific.inward_review(context), (
            steps[10] / "summary.json",
            steps[10] / "multiview_base_vs_inward32.png",
        ))
        command("30-pipeline-review", scientific.pipeline_review(context), (
            steps[10] / "step_by_step_overview.png",
        ))
    adopted = paths.final_texture / "adopted_target.env"
    action("31-adopted-handoff", (adopted,), lambda: _write_text(
        adopted, _adopted_environment(context)
    ))
    return receipts


def run_target_preprocess(plan: CandidateCasePlan, *, gpu: int = 0, review: bool = True) -> Path:
    """Execute or resume the exact target-to-handoff graph for one case."""

    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise TargetPreprocessError("gpu must be a non-negative integer")
    context = load_target_preprocess_context(plan)
    ga_runtime = verify_ga_preprocess_runtime()
    vhap_runtime = verify_vhap_preprocess_runtime()
    flux2_runtime = verify_flux2_runtime()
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

    receipts = _run_graph(context, gpu=gpu, review=review)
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
            "review_panels": review,
            "stage_receipts": [_artifact(path) for path in receipts],
            "preprocess_assets": {
                "root": str(context.assets.root),
                "tree_sha256": context.assets.tree_sha256,
                "vhap_runtime": str(context.assets.vhap_runtime),
                "landmark_fallback_policy": {
                    "path": str(LANDMARK_FALLBACK_POLICY),
                    "sha256": LANDMARK_FALLBACK_POLICY_SHA256,
                },
                "historical_landmark_affine_policy": {
                    "path": str(HISTORICAL_LANDMARK_AFFINE_POLICY),
                    "sha256": HISTORICAL_LANDMARK_AFFINE_POLICY_SHA256,
                },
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
