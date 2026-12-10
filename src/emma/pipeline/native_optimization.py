"""Python-native execution of the approved Full V11 optimization graph."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import shlex
from typing import Any, Callable, Mapping, Sequence

from emma.pipeline import native_optimization_inventory
from emma.pipeline.native_optimization_inventory import (
    FIRST_SURFACE_IMPLEMENTATION_MODULES,
    ROUTECORE_IMPLEMENTATION_FILES,
    native_preblend,
    native_parent_selector,
    native_child_birth,
    native_no_adaptive_subdivision,
    native_no_editability_maps,
    native_hair_normal_snap,
    native_hair_routes,
    native_route_controls,
    native_route_materializer,
    native_routecore_artifacts,
    native_routecore_process,
    native_routecore_stages,
    native_scale_routes,
    native_sh0_finish,
    native_flame_pose_cache,
    native_surface_subdivision,
    native_topology_lineage,
)
from emma.optimization import commands as optimization_commands
from emma.optimization import environment as optimization_environment
from emma.optimization.context import (
    OptimizationContext,
    OptimizationContextError,
    load_optimization_context,
)
from emma.optimization.recipes import (
    ExecutionRecipeError,
    FULL_RECIPE_ID,
    resolve_execution_recipe,
)
from emma.optimization.process import (
    OptimizationProcessError,
    build_environment,
    publish_stage_receipt,
    run_command,
    stage_is_current,
    sha256,
)
from emma.runtime.profile import fingerprint


class NativeOptimizationError(RuntimeError):
    """Raised when the native Full V11 graph cannot continue safely."""


def build_optimization_environment(
    context: OptimizationContext, *, run_id: str, gpu: int
) -> dict[str, str]:
    """Compatibility seam over the single environment-binding owner."""

    return optimization_environment.build_optimization_environment(
        context,
        run_id=run_id,
        gpu=gpu,
        _environment_builder=build_environment,
    )


def _write_exclusive(path: Path, payload: bytes, mode: int = 0o444) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
        mode,
    )
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise NativeOptimizationError(f"short write: {path}")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _ensure_compatibility_map_env(context: OptimizationContext) -> None:
    values = {
        "GSEDIT_HUMAN_CKPT": context.inputs.checkpoint,
        "GSEDIT_SOURCE_PATH": context.inputs.source_scene,
        "GSEDIT_FLAME_MOTION_SOURCE_DIR": context.inputs.flame_motion_source,
        "GSEDIT_TEXTURE_OBJ": context.inputs.target_obj,
        "GSEDIT_TEMPLATE_OBJ": context.inputs.target_template,
        "GSEDIT_FRONT_GT": context.inputs.target_front,
        "GSEDIT_VHAP_CANONICAL_FLAME_PARAM": context.inputs.target_param,
        "GSEDIT_ROUTE_DIR": context.inputs.route_dir,
        "GSEDIT_ROUTE_DISTRIBUTION_DIR": context.inputs.route_distribution_dir,
        "GSEDIT_HUMAN_DISTRIBUTION_PRIOR_DIR": context.inputs.distribution_prior_dir,
        "GSEDIT_MV_CAMERA_IDS": context.recipe.camera.camera_ids,
        "GSEDIT_MV_FRONT_CAMERA_IDS": context.recipe.camera.front_camera_ids,
        "GSEDIT_MV_EXTRA_FRONT_CAMERA_JSON": context.inputs.front_camera,
        "GSEDIT_CANONICAL_FRONT_INDICES": context.recipe.camera.canonical_front_indices,
        "GSEDIT_FRONT_VIEW_ID": context.recipe.camera.front_view_id,
        "GSEDIT_MV_VIEW_COUNT": context.recipe.camera.view_count,
        "GSEDIT_MV_FRONT_MOTION_NPZ": context.inputs.neutral_motion,
        "GSEDIT_MV_FRONT_MOTION_FIELDS": context.recipe.camera.motion_fields,
        "GSEDIT_MV_SIDE_MOTION_NPZ": context.inputs.side_motion,
        "GSEDIT_MV_SIDE_MOTION_FIELDS": context.recipe.camera.motion_fields,
        "FRONT_RELIABLE_PROTECT_MASK": context.inputs.front_reliable_protect_mask,
        "PIPELINE_MODE": "headonly",
    }
    payload = "".join(
        f"{name}={shlex.quote(str(value))}\n" for name, value in sorted(values.items())
    ).encode("utf-8")
    path = context.paths.compatibility_map_env
    if path.exists():
        if path.is_symlink() or path.read_bytes() != payload:
            raise NativeOptimizationError(f"stale compatibility map environment: {path}")
        return
    _write_exclusive(path, payload)


def _stage_fingerprint(
    context: OptimizationContext,
    stage_id: str,
    commands: Sequence[Sequence[str | Path]],
    dependencies: Sequence[Path],
    implementation_files: Sequence[Path],
) -> str:
    payload = {
        "full_v11_recipe": context.recipe.to_dict(),
        "stage_id": stage_id,
        "commands": [[str(value) for value in command] for command in commands],
        "map_manifest_sha256": sha256(context.inputs.map_manifest),
    }
    if dependencies:
        payload["dependencies"] = [
            {"path": str(path), "sha256": sha256(path)} for path in dependencies
        ]
    if implementation_files:
        payload["implementation_files"] = [
            {"path": str(path), "sha256": sha256(path)}
            for path in implementation_files
        ]
    if stage_id in {
        "v11-parent-selection",
        "v11-child-birth",
        "no-adaptive-subdivision",
        "source-mesh-retained",
        "v11-joint-routes",
        "v11-joint",
        "v11-sh0",
        "v11-hair-routes",
        "v11-hair-appearance",
        "v11-hair-normal-snap",
        "v11-hair-surface",
        "v11-first-surface",
        "v11-final-manifest",
    }:
        payload["warmup_receipt_sha256"] = sha256(
            context.paths.warmup_receipt
        )
    return fingerprint(payload)


def _run_stage(
    context: OptimizationContext,
    *,
    stage_id: str,
    outputs: Sequence[Path],
    commands: Sequence[Sequence[str | Path]],
    environment: Mapping[str, str],
    action: Callable[[], Mapping[str, Any] | None] | None = None,
    dependencies: Sequence[Path] = (),
    implementation_files: Sequence[Path] = (),
    timeout: int = 7200,
) -> None:
    receipt = context.paths.stage_receipts / f"{stage_id}.json"
    for dependency in dependencies:
        if not dependency.is_file() or dependency.is_symlink():
            raise NativeOptimizationError(f"missing or unsafe stage dependency: {dependency}")
    for implementation in implementation_files:
        if not implementation.is_file() or implementation.is_symlink():
            raise NativeOptimizationError(
                f"missing or unsafe stage implementation: {implementation}"
            )
    stage_fingerprint = _stage_fingerprint(
        context, stage_id, commands, dependencies, implementation_files
    )
    if stage_is_current(receipt, stage_fingerprint):
        print(f"[EMMA-OPT] stage={stage_id} status=verified-skip", flush=True)
        return
    if receipt.exists():
        raise NativeOptimizationError(f"stale stage receipt: {receipt}")
    existing = [path for path in outputs if path.exists()]
    if existing:
        raise NativeOptimizationError(
            f"unreceipted stage outputs exist for {stage_id}: {existing[:3]}"
        )
    processes: list[Mapping[str, Any]] = []
    if action is not None:
        action_record = action()
        if action_record is not None:
            processes.append(dict(action_record))
    for index, command in enumerate(commands):
        suffix = "" if len(commands) == 1 else f"-{index + 1:02d}"
        processes.append(
            run_command(
                f"{stage_id}{suffix}",
                command,
                environment=environment,
                log_root=context.paths.logs,
                timeout=timeout,
            )
        )
    publish_stage_receipt(
        receipt=receipt,
        stage_id=stage_id,
        recipe_fingerprint=stage_fingerprint,
        outputs=outputs,
        processes=processes,
    )


def _copy_coverage(context: OptimizationContext) -> Mapping[str, Any]:
    destination = context.paths.coverage_checkpoint
    destination.parent.mkdir(parents=True, exist_ok=False)
    with context.paths.preblend_checkpoint.open("rb") as source, destination.open("xb") as target:
        shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
        target.flush()
        os.fsync(target.fileno())
    _write_exclusive(
        context.paths.coverage_summary,
        b'{"schema_version":1,"operation":"pass_through","target_surface_birth":false}\n',
    )
    return {
        "operation": "byte-copy",
        "source": str(context.paths.preblend_checkpoint),
        "destination": str(destination),
    }


def _paired_warmup_manifest(context: OptimizationContext) -> Path:
    return context.paths.provenance_dir / "paired_full_warmup.json"


def _copy_paired_full_warmup(
    context: OptimizationContext,
    paired: OptimizationContext,
) -> Mapping[str, Any]:
    """Copy the paired Full warmup without rerunning stochastic training."""

    source = paired.paths.warmup_checkpoint
    destination = context.paths.warmup_checkpoint
    destination.parent.mkdir(parents=True, exist_ok=False)
    with source.open("rb") as input_stream, destination.open("xb") as output_stream:
        shutil.copyfileobj(input_stream, output_stream, length=4 * 1024 * 1024)
        output_stream.flush()
        os.fsync(output_stream.fileno())
    source_sha = sha256(source)
    if sha256(destination) != source_sha:
        raise NativeOptimizationError(
            "paired no-adaptive warmup copy is not byte-identical"
        )
    document = {
        "schema_version": 1,
        "kind": "emms.paired-full-warmup",
        "operation": "byte_copy",
        "only_downstream_change": "adaptive_subdivision_disabled",
        "source_recipe_id": paired.recipe.recipe_id,
        "source_checkpoint": str(source),
        "source_checkpoint_sha256": source_sha,
        "source_warmup_receipt": str(paired.paths.warmup_receipt),
        "source_warmup_receipt_sha256": sha256(paired.paths.warmup_receipt),
        "destination_recipe_id": context.recipe.recipe_id,
        "destination_checkpoint": str(destination),
        "destination_checkpoint_sha256": source_sha,
    }
    _write_exclusive(
        _paired_warmup_manifest(context),
        (json.dumps(document, sort_keys=True, indent=2) + "\n").encode("utf-8"),
    )
    return {
        "operation": "paired-full-warmup-byte-copy",
        "source": str(source),
        "destination": str(destination),
        "sha256": source_sha,
    }


def _build_pass_through_topology(
    context: OptimizationContext,
) -> Mapping[str, Any]:
    contract_fields = (
        {
            "paired_full_warmup": True,
            "adaptive_subdivision": False,
        }
        if context.recipe.target_mesh_refinement_enabled
        else {
            "source_supporting_mesh_retained": True,
            "target_shape_static_adoption": False,
            "target_surface_replacement": False,
        }
    )
    return native_no_adaptive_subdivision.build_pass_through_topology(
        warmup_checkpoint=context.paths.warmup_checkpoint,
        warmup_root_lineage=(
            context.paths.warmup_routes / "route_root_parent_indices.npy"
        ),
        checkpoint=context.paths.birth_checkpoint,
        summary=context.paths.birth_summary,
        selected_parents=context.paths.birth_parents,
        parent_lineage=context.paths.birth_parent_lineage,
        root_lineage=context.paths.birth_root_lineage,
        lineage_slot=context.paths.birth_lineage_slot,
        topology_manifest=context.paths.birth_topology_manifest,
        contract_fields=contract_fields,
    )


def _no_editability_route_dir(context: OptimizationContext) -> Path:
    return context.paths.provenance_dir / "no_editability_maps_routes_v1"


def _use_no_editability_route_view(
    context: OptimizationContext,
) -> tuple[OptimizationContext, Path]:
    """Return a context bound to its isolated route view and canonical source."""

    canonical = context.inputs.route_dir
    effective = _no_editability_route_dir(context)
    return (
        replace(context, inputs=replace(context.inputs, route_dir=effective)),
        canonical,
    )


def _build_route_controls(context: OptimizationContext) -> Mapping[str, Any]:
    summary = native_route_controls.build_route_controls(
        route_dir=context.inputs.route_dir,
        source_checkpoint=context.inputs.checkpoint,
        output_dir=context.paths.controls_dir,
        parameters=native_route_controls.RouteControlParameters(
            geo_opacity_release=1.0,
            app_opacity_release=0.0,
        ),
    )
    return {
        "operation": "native-route-controls-v1",
        "source_count": summary["source_count"],
        "implementation": str(Path(native_route_controls.__file__).resolve()),
    }


def _require_warmup_receipt(context: OptimizationContext) -> Path:
    """Authenticate the warm-up stage receipt and its checkpoint output."""

    path = context.paths.warmup_receipt
    if not path.is_file() or path.is_symlink():
        raise NativeOptimizationError(f"warm-up stage receipt is missing: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        claimed = document.pop("receipt_payload_sha256")
    except (KeyError, OSError, json.JSONDecodeError) as error:
        raise NativeOptimizationError("invalid warm-up stage receipt") from error
    expected_stage = (
        "warmup"
        if context.recipe.adaptive_subdivision_enabled
        else "paired-full-warmup"
    )
    outputs = document.get("outputs", [])
    checkpoint_records = [
        record
        for record in outputs
        if record.get("path") == str(context.paths.warmup_checkpoint)
    ]
    if (
        claimed != fingerprint(document)
        or document.get("kind") != "emms.native-optimization-stage-receipt"
        or document.get("stage_id") != expected_stage
        or document.get("legacy_paths_opened") != 0
        or document.get("network_fallback") is not False
        or len(checkpoint_records) != 1
        or checkpoint_records[0].get("size_bytes")
        != context.paths.warmup_checkpoint.stat().st_size
        or checkpoint_records[0].get("sha256")
        != sha256(context.paths.warmup_checkpoint)
    ):
        raise NativeOptimizationError("warm-up stage receipt contract mismatch")
    return path


def _hair_route_outputs(context: OptimizationContext) -> list[Path]:
    names = (
        "gaussian_src_pres.npy",
        "gaussian_geo_edit.npy",
        "gaussian_app_edit.npy",
        "gaussian_opacity_edit.npy",
        "gaussian_scale_expand.npy",
        "gaussian_scale_shrink.npy",
    )
    return [
        context.paths.hair_summary,
        context.paths.hair_family_mask,
        *(context.paths.hair_appearance_routes / name for name in names),
        *(context.paths.hair_surface_routes / name for name in names),
    ]


def _hair_decision(context: OptimizationContext) -> tuple[str, int]:
    try:
        summary = json.loads(context.paths.hair_summary.read_text(encoding="utf-8"))
        decision = str(summary["decision"]).strip().lower()
        family_count = int(summary["family_count"])
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise NativeOptimizationError("invalid hair2skin route summary") from error
    if summary.get("schema_version") != 2 or decision not in {"apply", "skip"}:
        raise NativeOptimizationError("unsupported hair2skin route summary contract")
    if family_count < 0:
        raise NativeOptimizationError("negative hair2skin family count")
    minimum = context.recipe.hair_to_skin.minimum_family_count
    if (decision == "apply") != (family_count >= minimum):
        raise NativeOptimizationError("hair2skin decision and family count disagree")
    return decision, family_count


def _publish_final_manifest(
    context: OptimizationContext,
    *,
    case_key: str,
    run_id: str,
    hair_decision: str,
    hair_family_count: int,
    first_surface_source: Path,
) -> Mapping[str, Any]:
    paths = context.paths
    stages = sorted(paths.stage_receipts.glob("*.json"))
    document = {
        "schema_version": 1,
        "kind": "emms.native-full-v11-optimization",
        "status": "completed",
        "case_key": case_key,
        "run_id": run_id,
        "recipe": context.recipe.to_dict(),
        "recipe_fingerprint": context.recipe.fingerprint,
        "artifacts": {
            "final_checkpoint": {
                "path": str(paths.final_checkpoint),
                "sha256": sha256(paths.final_checkpoint),
            },
            "first_surface_color_checkpoint": {
                "path": str(paths.first_surface_color_checkpoint),
                "sha256": sha256(paths.first_surface_color_checkpoint),
            },
            "first_surface_source": {
                "path": str(first_surface_source),
                "sha256": sha256(first_surface_source),
            },
        },
        "hair2skin": {
            "decision": hair_decision,
            "family_count": hair_family_count,
        },
        "stage_receipts": [
            {"path": str(path), "sha256": sha256(path)} for path in stages
        ],
        "candidate_runtime": {
            "legacy_paths_opened": 0,
            "network_fallback": False,
        },
    }
    document["manifest_payload_sha256"] = fingerprint(document)
    _write_exclusive(
        paths.final_manifest,
        (json.dumps(document, sort_keys=True, indent=2) + "\n").encode("utf-8"),
    )
    return {
        "operation": "publish-final-manifest",
        "stage_receipt_count": len(stages),
        "final_checkpoint": str(paths.final_checkpoint),
    }


def _initialize(context: OptimizationContext) -> None:
    if context.paths.root.exists():
        if context.paths.root.is_symlink() or not context.paths.root.is_dir():
            raise NativeOptimizationError(f"unsafe optimization root: {context.paths.root}")
    else:
        context.paths.root.mkdir(parents=True)
    context.paths.stage_receipts.mkdir(exist_ok=True)
    context.paths.logs.mkdir(exist_ok=True)
    context.paths.topology_dir.mkdir(parents=True, exist_ok=True)
    _ensure_compatibility_map_env(context)


def _run_warmup_pipeline(
    context: OptimizationContext,
    *,
    case_key: str,
    run_id: str,
    environment: Mapping[str, str],
    canonical_route_dir: Path | None,
) -> Path:
    """Run the fixed pre-warmup graph and return its terminal receipt."""

    paths = context.paths
    if canonical_route_dir is not None:
        route_outputs = native_no_editability_maps.route_view_outputs(
            canonical_route_dir, context.inputs.route_dir
        )
        route_dependencies = tuple(
            sorted(canonical_route_dir.iterdir(), key=lambda path: path.name)
        )
        _run_stage(
            context,
            stage_id="no-editability-route-view",
            outputs=route_outputs,
            commands=[],
            environment=environment,
            action=lambda: native_no_editability_maps.materialize_route_view(
                source_dir=canonical_route_dir,
                output_dir=context.inputs.route_dir,
            ),
            dependencies=route_dependencies,
            implementation_files=[
                Path(native_no_editability_maps.__file__).resolve()
            ],
        )

    controls_outputs = [
        paths.controls_dir / "summary.json",
        paths.controls_dir / "outputs.env",
        paths.controls_dir / "gaussian_source_anchor_geo_edit.npy",
        paths.controls_dir / "gaussian_source_anchor_app_edit.npy",
        paths.controls_dir / "gaussian_source_anchor_opacity_edit.npy",
        paths.controls_dir / "gaussian_source_alpha_preserve.npy",
        paths.controls_dir / "gaussian_splat_transport_mask.npy",
        paths.controls_dir / "gaussian_splat_transport_target_local.npy",
        paths.controls_dir / "gaussian_hair2skin_volume.npy",
    ]
    _run_stage(
        context,
        stage_id="route-controls",
        outputs=controls_outputs,
        commands=[],
        environment=environment,
        action=lambda: _build_route_controls(context),
        implementation_files=[Path(native_route_controls.__file__).resolve()],
    )
    _run_stage(
        context,
        stage_id="preblend",
        outputs=[
            paths.preblend_checkpoint,
            paths.preblend_dir / "selected_ids.npy",
            paths.preblend_dir / "selected_mask.npy",
            paths.preblend_dir / "summary.json",
        ],
        commands=[optimization_commands.preblend(context)],
        environment=environment,
        implementation_files=[Path(native_preblend.__file__).resolve()],
    )
    _run_stage(
        context,
        stage_id="scale-routes",
        outputs=[
            paths.scale_dir / "summary.json",
            paths.scale_dir / "gaussian_scale_expand.npy",
            paths.scale_dir / "gaussian_scale_shrink.npy",
            paths.scale_dir / "gaussian_scale_gate.npy",
        ],
        commands=[optimization_commands.scale_routes(context)],
        environment=environment,
        implementation_files=[Path(native_scale_routes.__file__).resolve()],
    )
    _run_stage(
        context,
        stage_id="coverage-pass-through",
        outputs=[paths.coverage_checkpoint, paths.coverage_summary],
        commands=[],
        environment=environment,
        action=lambda: _copy_coverage(context),
    )
    identity_lineage = paths.topology_dir / "source_identity_indices.npy"
    identity_manifest = paths.topology_dir / "source_identity_manifest.json"
    _run_stage(
        context,
        stage_id="warmup-routes",
        outputs=[
            identity_lineage,
            identity_manifest,
            paths.warmup_routes / "route_lineage_manifest.json",
            paths.warmup_routes / "route_outputs.env",
        ],
        commands=[
            optimization_commands.derive_identity_lineage(context),
            optimization_commands.materialize_warmup_routes(context),
            optimization_commands.validate_routes(
                context, paths.coverage_checkpoint, paths.warmup_routes
            ),
        ],
        environment=environment,
        implementation_files=[
            Path(native_topology_lineage.__file__).resolve(),
            Path(native_route_materializer.__file__).resolve(),
        ],
    )
    warmup_environment = dict(environment)
    warmup_environment["GSEDIT_ROUTE_LINEAGE_MANIFEST"] = str(
        paths.warmup_routes / "route_lineage_manifest.json"
    )
    if context.recipe.adaptive_subdivision_enabled:
        warmup_stage = native_routecore_stages.warmup_stage(context)
        _run_stage(
            context,
            stage_id="warmup",
            outputs=[
                paths.warmup_checkpoint,
                paths.warmup_model / "routecore_recipe.json",
                paths.warmup_model / "cfg_args",
            ],
            commands=[
                native_routecore_process.process_command(warmup_stage.command)
            ],
            environment=warmup_environment,
            action=lambda: native_routecore_artifacts.publish_routecore_recipe(
                warmup_stage
            ),
            implementation_files=ROUTECORE_IMPLEMENTATION_FILES,
            timeout=10800,
        )
        return paths.stage_receipts / "warmup.json"

    try:
        paired = load_optimization_context(
            case_key=case_key,
            run_id=run_id,
            recipe=resolve_execution_recipe(FULL_RECIPE_ID),
        )
    except (ExecutionRecipeError, OptimizationContextError) as error:
        raise NativeOptimizationError(
            "no_adaptive_subdivision requires the paired Full case with "
            "the same run id"
        ) from error
    _require_warmup_receipt(paired)
    _run_stage(
        context,
        stage_id="paired-full-warmup",
        outputs=[
            paths.warmup_checkpoint,
            _paired_warmup_manifest(context),
        ],
        commands=[],
        environment=warmup_environment,
        action=lambda: _copy_paired_full_warmup(context, paired),
        dependencies=[
            paired.paths.warmup_checkpoint,
            paired.paths.warmup_receipt,
            paired.paths.stage_receipts / "warmup.json",
        ],
        implementation_files=[Path(__file__).resolve()],
    )
    return paths.stage_receipts / "paired-full-warmup.json"


def _run_topology_pipeline(
    context: OptimizationContext,
    *,
    through: str,
    environment: Mapping[str, str],
) -> Path | None:
    """Materialize the selected topology and its joint-route view."""

    paths = context.paths
    topology_birth_enabled = (
        context.recipe.adaptive_subdivision_enabled
        and context.recipe.target_mesh_refinement_enabled
    )
    if topology_birth_enabled:
        _run_stage(
            context,
            stage_id="v11-parent-selection",
            outputs=[
                paths.selector_summary,
                paths.selector_parents,
                paths.selector_metrics,
            ],
            commands=[optimization_commands.select_parents(context)],
            environment=environment,
            implementation_files=[
                Path(native_parent_selector.__file__).resolve(),
                Path(native_scale_routes.__file__).resolve(),
            ],
            timeout=10800,
        )
        if through == "selector":
            return paths.stage_receipts / "v11-parent-selection.json"

        _run_stage(
            context,
            stage_id="v11-child-birth",
            outputs=[
                paths.birth_checkpoint,
                paths.birth_summary,
                paths.birth_parents,
                paths.birth_metrics,
                paths.birth_route_parents,
                paths.birth_route_slots,
                paths.birth_child_counts,
                paths.birth_family_offsets,
                paths.birth_family_indices,
                paths.birth_parent_lineage,
                paths.birth_root_lineage,
                paths.birth_lineage_slot,
                paths.birth_topology_manifest,
            ],
            commands=[optimization_commands.birth_variable_children(context)],
            environment=environment,
            implementation_files=[
                Path(native_child_birth.__file__).resolve(),
                Path(native_surface_subdivision.__file__).resolve(),
                Path(native_parent_selector.__file__).resolve(),
                Path(native_scale_routes.__file__).resolve(),
            ],
            timeout=10800,
        )
    else:
        pass_through_stage = (
            "no-adaptive-subdivision"
            if context.recipe.target_mesh_refinement_enabled
            else "source-mesh-retained"
        )
        _run_stage(
            context,
            stage_id=pass_through_stage,
            outputs=[
                paths.birth_checkpoint,
                paths.birth_summary,
                paths.birth_parents,
                paths.birth_parent_lineage,
                paths.birth_root_lineage,
                paths.birth_lineage_slot,
                paths.birth_topology_manifest,
            ],
            commands=[],
            environment=environment,
            action=lambda: _build_pass_through_topology(context),
            dependencies=[
                paths.warmup_checkpoint,
                paths.warmup_receipt,
                paths.warmup_routes / "route_root_parent_indices.npy",
            ],
            implementation_files=[
                Path(native_no_adaptive_subdivision.__file__).resolve(),
                Path(native_topology_lineage.__file__).resolve(),
            ],
        )
        if through == "selector":
            return paths.stage_receipts / f"{pass_through_stage}.json"
    _run_stage(
        context,
        stage_id="v11-joint-routes",
        outputs=[paths.joint_route_manifest, paths.joint_route_environment],
        commands=[
            optimization_commands.materialize_joint_routes(context),
            optimization_commands.validate_routes(
                context, paths.birth_checkpoint, paths.joint_routes
            ),
        ],
        environment=environment,
        implementation_files=[Path(native_route_materializer.__file__).resolve()],
    )
    if through == "birth":
        return paths.stage_receipts / "v11-joint-routes.json"
    return None


def _run_joint_and_sh0_pipeline(
    context: OptimizationContext,
    *,
    through: str,
    environment: Mapping[str, str],
) -> tuple[Path | None, Mapping[str, str] | None]:
    """Run joint optimization and SH0 finishing for the selected topology."""

    paths = context.paths
    joint_stage = native_routecore_stages.joint_stage(context)
    joint_environment = dict(environment)
    joint_environment["GSEDIT_ROUTE_LINEAGE_MANIFEST"] = str(
        paths.joint_route_manifest
    )
    _run_stage(
        context,
        stage_id="v11-joint",
        outputs=[
            paths.joint_checkpoint,
            paths.joint_model / "routecore_recipe.json",
            paths.joint_model / "cfg_args",
        ],
        commands=[
            native_routecore_process.process_command(joint_stage.command),
            optimization_commands.validate_routes(
                context, paths.joint_checkpoint, paths.joint_routes
            ),
        ],
        environment=joint_environment,
        action=lambda: native_routecore_artifacts.publish_routecore_recipe(
            joint_stage
        ),
        implementation_files=ROUTECORE_IMPLEMENTATION_FILES,
        timeout=10800,
    )
    if through == "joint":
        return paths.stage_receipts / "v11-joint.json", None

    downstream_environment = dict(joint_environment)
    downstream_environment["GSEDIT_ROUTE_DIR"] = str(paths.joint_routes)
    downstream_environment["MAP_OUTPUTS_ENV"] = str(paths.joint_route_environment)
    _run_stage(
        context,
        stage_id="v11-sh0",
        outputs=[paths.sh0_checkpoint, paths.sh0_dir / "summary.json"],
        commands=[
            optimization_commands.finish_sh0(context),
            optimization_commands.validate_routes(
                context, paths.sh0_checkpoint, paths.joint_routes
            ),
        ],
        environment=downstream_environment,
        dependencies=[paths.stage_receipts / "v11-joint.json"],
        implementation_files=[
            Path(native_sh0_finish.__file__).resolve(),
            Path(native_flame_pose_cache.__file__).resolve(),
            Path(native_parent_selector.__file__).resolve(),
        ],
        timeout=10800,
    )
    if through == "sh0":
        return paths.stage_receipts / "v11-sh0.json", None
    return None, downstream_environment


def _run_hair_and_final_pipeline(
    context: OptimizationContext,
    *,
    case_key: str,
    run_id: str,
    through: str,
    downstream_environment: Mapping[str, str],
) -> Path:
    """Run optional hair refinement and publish the final optimization manifest."""

    paths = context.paths
    _run_stage(
        context,
        stage_id="v11-hair-routes",
        outputs=_hair_route_outputs(context),
        commands=[optimization_commands.build_hair_routes(context)],
        environment=downstream_environment,
        dependencies=[
            paths.stage_receipts / "v11-sh0.json",
            paths.stage_receipts / "v11-joint-routes.json",
        ],
        implementation_files=[Path(native_hair_routes.__file__).resolve()],
    )
    hair_decision, hair_family_count = _hair_decision(context)
    if hair_decision == "apply":
        hair_appearance_stage = native_routecore_stages.hair_appearance_stage(
            context
        )
        _run_stage(
            context,
            stage_id="v11-hair-appearance",
            outputs=[
                paths.hair_appearance_checkpoint,
                paths.hair_appearance_model / "routecore_recipe.json",
                paths.hair_appearance_model / "cfg_args",
            ],
            commands=[
                native_routecore_process.process_command(
                    hair_appearance_stage.command
                )
            ],
            environment=downstream_environment,
            action=lambda: native_routecore_artifacts.publish_routecore_recipe(
                hair_appearance_stage
            ),
            dependencies=[
                paths.stage_receipts / "v11-sh0.json",
                paths.stage_receipts / "v11-hair-routes.json",
            ],
            implementation_files=ROUTECORE_IMPLEMENTATION_FILES,
            timeout=10800,
        )
        hair_surface_stage = native_routecore_stages.hair_surface_stage(context)
        _run_stage(
            context,
            stage_id="v11-hair-normal-snap",
            outputs=[paths.hair_normal_checkpoint, paths.hair_normal_summary],
            commands=[optimization_commands.hair_normal_snap(context)],
            environment=downstream_environment,
            dependencies=[paths.stage_receipts / "v11-hair-appearance.json"],
            implementation_files=[Path(native_hair_normal_snap.__file__).resolve()],
        )
        _run_stage(
            context,
            stage_id="v11-hair-surface",
            outputs=[
                paths.hair_surface_checkpoint,
                paths.hair_surface_model / "routecore_recipe.json",
                paths.hair_surface_model / "cfg_args",
            ],
            commands=[
                native_routecore_process.process_command(
                    hair_surface_stage.command
                ),
                optimization_commands.validate_routes(
                    context, paths.hair_surface_checkpoint, paths.joint_routes
                ),
            ],
            environment=downstream_environment,
            action=lambda: native_routecore_artifacts.publish_routecore_recipe(
                hair_surface_stage
            ),
            dependencies=[
                paths.stage_receipts / "v11-hair-normal-snap.json",
                paths.stage_receipts / "v11-hair-routes.json",
            ],
            implementation_files=ROUTECORE_IMPLEMENTATION_FILES,
            timeout=10800,
        )
        first_surface_source = paths.hair_surface_checkpoint
        first_surface_source_tag = f"{paths.pipeline_tag}_hair2skin_surface_surface"
        first_surface_source_iteration = context.recipe.hair_to_skin.surface_iterations
        hair_receipt = paths.stage_receipts / "v11-hair-surface.json"
    else:
        first_surface_source = paths.sh0_checkpoint
        first_surface_source_tag = f"{paths.pipeline_tag}_sh0"
        first_surface_source_iteration = context.recipe.sh0_checkpoint_iteration
        hair_receipt = paths.stage_receipts / "v11-hair-routes.json"
    if through == "hair":
        return hair_receipt

    _run_stage(
        context,
        stage_id="v11-first-surface",
        outputs=[
            paths.first_surface_color_checkpoint,
            paths.final_checkpoint,
            paths.first_surface_summary,
            paths.first_surface_history,
            paths.first_surface_selection,
        ],
        commands=[
            optimization_commands.finish_first_surface(
                context,
                source_checkpoint=first_surface_source,
                source_tag=first_surface_source_tag,
                source_iteration=first_surface_source_iteration,
            ),
            optimization_commands.validate_routes(
                context, paths.final_checkpoint, paths.joint_routes
            ),
        ],
        environment=downstream_environment,
        dependencies=[hair_receipt],
        implementation_files=[
            Path(module.__file__).resolve()
            for module in FIRST_SURFACE_IMPLEMENTATION_MODULES
        ],
        timeout=10800,
    )
    _run_stage(
        context,
        stage_id="v11-final-manifest",
        outputs=[paths.final_manifest],
        commands=[],
        environment=downstream_environment,
        dependencies=[paths.stage_receipts / "v11-first-surface.json"],
        action=lambda: _publish_final_manifest(
            context,
            case_key=case_key,
            run_id=run_id,
            hair_decision=hair_decision,
            hair_family_count=hair_family_count,
            first_surface_source=first_surface_source,
        ),
    )
    return paths.final_manifest


def run_native_optimization(
    *,
    case_key: str,
    run_id: str,
    gpu: int = 0,
    through: str = "warmup",
    recipe_id: str = FULL_RECIPE_ID,
) -> Path:
    """Run the native optimizer through a named verified stage.

    The first executable milestone intentionally stops at ``warmup``. Later
    stages are added to the same typed graph only after this common branch is
    authenticated, so a downstream failure cannot invalidate completed work.
    """

    if through not in {"warmup", "selector", "birth", "joint", "sh0", "hair", "final"}:
        raise NativeOptimizationError(
            "native optimization --through must be warmup, selector, birth, joint, "
            "sh0, hair, or final"
        )
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise NativeOptimizationError("gpu must be a non-negative integer")
    try:
        recipe = resolve_execution_recipe(recipe_id)
        context = load_optimization_context(
            case_key=case_key, run_id=run_id, recipe=recipe
        )
    except (ExecutionRecipeError, OptimizationContextError) as error:
        raise NativeOptimizationError(str(error)) from error
    canonical_route_dir: Path | None = None
    if not context.recipe.editability_maps_enabled:
        context, canonical_route_dir = _use_no_editability_route_view(context)
    _initialize(context)
    environment = build_optimization_environment(context, run_id=run_id, gpu=gpu)
    warmup_receipt = _run_warmup_pipeline(
        context,
        case_key=case_key,
        run_id=run_id,
        environment=environment,
        canonical_route_dir=canonical_route_dir,
    )
    if through == "warmup":
        return warmup_receipt

    _require_warmup_receipt(context)
    receipt = _run_topology_pipeline(
        context, through=through, environment=environment
    )
    if receipt is not None:
        return receipt

    receipt, downstream_environment = _run_joint_and_sh0_pipeline(
        context, through=through, environment=environment
    )
    if receipt is not None:
        return receipt
    if downstream_environment is None:
        raise NativeOptimizationError(
            "joint/SH0 pipeline did not provide its downstream environment"
        )

    return _run_hair_and_final_pipeline(
        context,
        case_key=case_key,
        run_id=run_id,
        through=through,
        downstream_environment=downstream_environment,
    )


__all__ = [
    "NativeOptimizationError",
    "build_optimization_environment",
    "run_native_optimization",
]
