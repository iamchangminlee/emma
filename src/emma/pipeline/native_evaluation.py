"""Serial one-GPU launcher for frozen EMMS novel-view renders."""

from __future__ import annotations

from pathlib import Path

from emma.evaluation.protocol import (
    EvaluationCase,
    EvaluationProtocolError,
    load_evaluation_case,
)
from emma.evaluation.provenance import (
    checkpoint_loader_provenance,
    coverage_primitives_provenance,
    flame_identity_provenance,
    flame_motion_provenance,
    gaussian_rgb_renderer_provenance,
    gcd_metric_provenance,
    minicam_provenance,
    model_loader_provenance,
    textured_mesh_renderer_provenance,
)
from emma.optimization.process import (
    PYTHON,
    OptimizationProcessError,
    build_environment,
    publish_stage_receipt,
    run_command,
    sha256,
    stage_is_current,
)
from emma.optimization.recipes import FULL_RECIPE_ID, execution_cache_run_id
from emma.runtime.profile import fingerprint


class NativeEvaluationError(RuntimeError):
    """Raised when a native evaluation stage fails closed."""


def _seed_bindings(case: EvaluationCase) -> dict[str, str]:
    seed = int(case.optimization.recipe.random_seed)
    bindings = {
        "EMMS_RANDOM_SEED": str(seed),
        "PYTHONHASHSEED": str(seed),
    }
    if case.optimization.recipe.recipe_id.startswith("emms_dev_"):
        from emma.development.experiment import experiment_environment_bindings

        bindings.update(
            experiment_environment_bindings(case.optimization.recipe.recipe_id)
        )
    return bindings


def _append_recipe_argument(command: list[str | Path], recipe_id: str) -> None:
    """Keep the approved Full argv unchanged; identify non-Full runs explicitly."""

    if recipe_id != FULL_RECIPE_ID:
        command.extend(("--recipe-id", recipe_id))


def _environment_run_id(run_id: str, recipe_id: str) -> str:
    return execution_cache_run_id(run_id, recipe_id)


def run_native_render(
    *,
    case_key: str,
    run_id: str,
    scope: str,
    gpu: int = 0,
    save_video: bool = False,
    recipe_id: str = FULL_RECIPE_ID,
) -> Path:
    from emma.evaluation.render import RenderError, expected_inputs, verify_render_manifest
    if scope not in {"neutral", "animation"}:
        raise NativeEvaluationError("scope must be neutral or animation")
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise NativeEvaluationError("gpu must be a non-negative integer")
    try:
        case = load_evaluation_case(
            case_key=case_key, run_id=run_id, recipe_id=recipe_id
        )
    except EvaluationProtocolError as error:
        raise NativeEvaluationError(str(error)) from error
    output = case.output_root / scope
    manifest = output / "render_manifest.json"
    receipt_root = case.optimization.plan.evaluation_root / "_stage_receipts"
    log_root = case.optimization.plan.evaluation_root / "_logs"
    receipt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    stage_id = f"render-{scope}"
    command: list[str | Path] = [
        PYTHON,
        "-m",
        "emma.evaluation.render",
        "--case",
        case_key,
        "--run-id",
        run_id,
        "--scope",
        scope,
    ]
    if save_video:
        command.append("--save-video")
    _append_recipe_argument(command, recipe_id)
    media_runtime = None
    if save_video:
        from emma.runtime.media_runtime import verify_media_runtime

        media_runtime = verify_media_runtime()
    stage_inputs = {
        "kind": "emms.native-render-stage",
        "recipe_fingerprint": case.optimization.recipe.fingerprint,
        "protocol_sha256": case.protocol_sha256,
        "optimization_manifest_sha256": sha256(case.optimization.paths.final_manifest),
        "scope": scope,
        "save_video": save_video,
        "checkpoint_loader": checkpoint_loader_provenance(),
        "flame_identity": flame_identity_provenance(),
        "flame_motion": (
            flame_motion_provenance() if scope == "animation" else None
        ),
        "gaussian_rgb_renderer": gaussian_rgb_renderer_provenance(),
        "model_loader": model_loader_provenance(),
        "minicam": minicam_provenance(),
        "command": [str(value) for value in command],
    }
    if media_runtime is not None:
        stage_inputs["media_runtime"] = media_runtime
    stage_fingerprint = fingerprint(stage_inputs)
    receipt = receipt_root / f"{stage_id}.json"
    if stage_is_current(receipt, stage_fingerprint):
        try:
            verify_render_manifest(manifest, expected_inputs(case, scope, save_video))
        except RenderError as error:
            raise NativeEvaluationError(str(error)) from error
        print(f"[EMMA-EVAL] stage={stage_id} status=verified-skip", flush=True)
        return receipt
    if receipt.exists():
        raise NativeEvaluationError(f"stale render stage receipt: {receipt}")
    environment = build_environment(
        run_id=_environment_run_id(run_id, recipe_id),
        gpu=gpu,
        output_root=case.optimization.plan.evaluation_root,
        bindings=_seed_bindings(case),
    )
    if save_video:
        from emma.runtime.media_runtime import append_media_pythonpath

        append_media_pythonpath(environment, media_runtime)
    try:
        process = run_command(
            stage_id,
            command,
            environment=environment,
            log_root=log_root,
            timeout=7200,
        )
        verify_render_manifest(manifest, expected_inputs(case, scope, save_video))
        publish_stage_receipt(
            receipt=receipt,
            stage_id=stage_id,
            recipe_fingerprint=stage_fingerprint,
            outputs=[manifest],
            processes=[process],
        )
    except (OptimizationProcessError, RenderError) as error:
        raise NativeEvaluationError(str(error)) from error
    return receipt


def run_native_source_render(
    *,
    case_key: str,
    run_id: str,
    scope: str,
    gpu: int = 0,
    recipe_id: str = FULL_RECIPE_ID,
) -> Path:
    from emma.evaluation.render import RenderError, verify_render_manifest
    from emma.evaluation.source_render import expected_source_inputs

    if scope not in {"neutral", "animation"}:
        raise NativeEvaluationError("scope must be neutral or animation")
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise NativeEvaluationError("gpu must be a non-negative integer")
    try:
        case = load_evaluation_case(
            case_key=case_key, run_id=run_id, recipe_id=recipe_id
        )
    except EvaluationProtocolError as error:
        raise NativeEvaluationError(str(error)) from error
    output = case.optimization.plan.evaluation_root / "source_reference" / scope
    manifest = output / "render_manifest.json"
    receipt_root = case.optimization.plan.evaluation_root / "_stage_receipts"
    log_root = case.optimization.plan.evaluation_root / "_logs"
    receipt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    stage_id = f"render-source-{scope}"
    command: list[str | Path] = [
        PYTHON,
        "-m",
        "emma.evaluation.source_render",
        "--case",
        case_key,
        "--run-id",
        run_id,
        "--scope",
        scope,
    ]
    _append_recipe_argument(command, recipe_id)
    stage_fingerprint = fingerprint(
        {
            "kind": "emms.native-source-render-stage",
            "source_checkpoint_sha256": sha256(case.optimization.inputs.checkpoint),
            "protocol_sha256": case.protocol_sha256,
            "scope": scope,
            "checkpoint_loader": checkpoint_loader_provenance(),
            "flame_motion": (
                flame_motion_provenance() if scope == "animation" else None
            ),
            "gaussian_rgb_renderer": gaussian_rgb_renderer_provenance(),
            "model_loader": model_loader_provenance(),
            "minicam": minicam_provenance(),
            "command": [str(value) for value in command],
        }
    )
    receipt = receipt_root / f"{stage_id}.json"
    if stage_is_current(receipt, stage_fingerprint):
        try:
            verify_render_manifest(manifest, expected_source_inputs(case, scope))
        except RenderError as error:
            raise NativeEvaluationError(str(error)) from error
        print(f"[EMMA-EVAL] stage={stage_id} status=verified-skip", flush=True)
        return receipt
    if receipt.exists():
        raise NativeEvaluationError(f"stale source-render stage receipt: {receipt}")
    environment = build_environment(
        run_id=_environment_run_id(run_id, recipe_id),
        gpu=gpu,
        output_root=case.optimization.plan.evaluation_root,
        bindings=_seed_bindings(case),
    )
    try:
        process = run_command(
            stage_id,
            command,
            environment=environment,
            log_root=log_root,
            timeout=7200,
        )
        verify_render_manifest(manifest, expected_source_inputs(case, scope))
        publish_stage_receipt(
            receipt=receipt,
            stage_id=stage_id,
            recipe_fingerprint=stage_fingerprint,
            outputs=[manifest],
            processes=[process],
        )
    except (OptimizationProcessError, RenderError) as error:
        raise NativeEvaluationError(str(error)) from error
    return receipt


def run_native_image_metrics(
    *,
    case_key: str,
    run_id: str,
    gpu: int = 0,
    batch_size: int = 16,
    recipe_id: str = FULL_RECIPE_ID,
    scope: str = "both",
) -> Path:
    from emma.evaluation.image_metrics import ImageMetricError, verify_image_metric_contract

    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise NativeEvaluationError("gpu must be a non-negative integer")
    if batch_size <= 0:
        raise NativeEvaluationError("batch_size must be positive")
    if scope not in {"both", "neutral", "animation"}:
        raise NativeEvaluationError("image metric scope must be both, neutral, or animation")
    try:
        case = load_evaluation_case(
            case_key=case_key, run_id=run_id, recipe_id=recipe_id
        )
    except EvaluationProtocolError as error:
        raise NativeEvaluationError(str(error)) from error
    output = case.optimization.plan.evaluation_root / "metrics" / "image"
    contract = output / "evaluation_contract.json"
    receipt_root = case.optimization.plan.evaluation_root / "_stage_receipts"
    log_root = case.optimization.plan.evaluation_root / "_logs"
    receipt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    command: list[str | Path] = [
        PYTHON,
        "-m",
        "emma.evaluation.image_metrics",
        "--case",
        case_key,
        "--run-id",
        run_id,
        "--batch-size",
        str(batch_size),
    ]
    _append_recipe_argument(command, recipe_id)
    if scope != "both":
        command.extend(("--scope", scope))
    scopes = ("neutral", "animation") if scope == "both" else (scope,)
    manifest_paths = [
        case.optimization.plan.evaluation_root / role / scope / "render_manifest.json"
        for role in ("source_reference", "renders")
        for scope in scopes
    ]
    for path in manifest_paths:
        if not path.is_file() or path.is_symlink():
            raise NativeEvaluationError(f"image metrics require completed render: {path}")
    stage_fingerprint = fingerprint(
        {
            "kind": "emms.native-image-metric-stage",
            "protocol_sha256": case.protocol_sha256,
            "render_manifests": [
                {"path": str(path), "sha256": sha256(path)} for path in manifest_paths
            ],
            "command": [str(value) for value in command],
        }
    )
    receipt = receipt_root / "image-metrics.json"
    if stage_is_current(receipt, stage_fingerprint):
        try:
            verify_image_metric_contract(contract, scopes)
        except ImageMetricError as error:
            raise NativeEvaluationError(str(error)) from error
        print("[EMMA-EVAL] stage=image-metrics status=verified-skip", flush=True)
        return receipt
    if receipt.exists():
        raise NativeEvaluationError(f"stale image-metric stage receipt: {receipt}")
    environment = build_environment(
        run_id=_environment_run_id(run_id, recipe_id),
        gpu=gpu,
        output_root=case.optimization.plan.evaluation_root,
        bindings=_seed_bindings(case),
    )
    try:
        process = run_command(
            "image-metrics",
            command,
            environment=environment,
            log_root=log_root,
            timeout=7200,
        )
        verify_image_metric_contract(contract, scopes)
        publish_stage_receipt(
            receipt=receipt,
            stage_id="image-metrics",
            recipe_fingerprint=stage_fingerprint,
            outputs=[
                contract,
                *(
                    artifact
                    for metric_scope in scopes
                    for artifact in (
                        output / metric_scope / "metrics.json",
                        output / metric_scope / "metrics.csv",
                    )
                ),
            ],
            processes=[process],
        )
    except (OptimizationProcessError, ImageMetricError) as error:
        raise NativeEvaluationError(str(error)) from error
    return receipt


def run_native_gcd(
    *, case_key: str, run_id: str, gpu: int = 0, recipe_id: str = FULL_RECIPE_ID
) -> Path:
    from emma.evaluation.gcd import GcdError, verify_gcd_contract

    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise NativeEvaluationError("gpu must be a non-negative integer")
    try:
        case = load_evaluation_case(
            case_key=case_key, run_id=run_id, recipe_id=recipe_id
        )
    except EvaluationProtocolError as error:
        raise NativeEvaluationError(str(error)) from error
    output = case.optimization.plan.evaluation_root / "metrics" / "gcd"
    contract = output / "gcd.json"
    table = output / "gcd.csv"
    receipt_root = case.optimization.plan.evaluation_root / "_stage_receipts"
    log_root = case.optimization.plan.evaluation_root / "_logs"
    receipt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    command: list[str | Path] = [
        PYTHON,
        "-m",
        "emma.evaluation.gcd",
        "--case",
        case_key,
        "--run-id",
        run_id,
    ]
    _append_recipe_argument(command, recipe_id)
    stage_fingerprint = fingerprint(
        {
            "kind": "emms.native-neutral-gcd-stage",
            "protocol_sha256": case.protocol_sha256,
            "source_checkpoint_sha256": sha256(case.optimization.inputs.checkpoint),
            "edited_checkpoint_sha256": sha256(case.optimization.paths.final_checkpoint),
            "target_shape_sha256": (
                sha256(case.optimization.inputs.target_param)
                if getattr(
                    case.optimization.recipe,
                    "target_mesh_refinement_enabled",
                    True,
                )
                else None
            ),
            "checkpoint_loader": checkpoint_loader_provenance(),
            "flame_identity": flame_identity_provenance(),
            "gcd_numerical_core": gcd_metric_provenance(),
            "model_loader": model_loader_provenance(),
            "command": [str(value) for value in command],
        }
    )
    receipt = receipt_root / "neutral-gcd.json"
    if stage_is_current(receipt, stage_fingerprint):
        try:
            verify_gcd_contract(contract)
        except GcdError as error:
            raise NativeEvaluationError(str(error)) from error
        print("[EMMA-EVAL] stage=neutral-gcd status=verified-skip", flush=True)
        return receipt
    if receipt.exists():
        raise NativeEvaluationError(f"stale GCD stage receipt: {receipt}")
    environment = build_environment(
        run_id=_environment_run_id(run_id, recipe_id),
        gpu=gpu,
        output_root=case.optimization.plan.evaluation_root,
        bindings=_seed_bindings(case),
    )
    try:
        process = run_command(
            "neutral-gcd",
            command,
            environment=environment,
            log_root=log_root,
            timeout=7200,
        )
        verify_gcd_contract(contract)
        publish_stage_receipt(
            receipt=receipt,
            stage_id="neutral-gcd",
            recipe_fingerprint=stage_fingerprint,
            outputs=[contract, table],
            processes=[process],
        )
    except (OptimizationProcessError, GcdError) as error:
        raise NativeEvaluationError(str(error)) from error
    return receipt


def run_native_coverage(
    *, case_key: str, run_id: str, gpu: int = 0, recipe_id: str = FULL_RECIPE_ID
) -> Path:
    from emma.evaluation.coverage import CoverageError, verify_coverage_contract

    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise NativeEvaluationError("gpu must be a non-negative integer")
    try:
        case = load_evaluation_case(
            case_key=case_key, run_id=run_id, recipe_id=recipe_id
        )
    except EvaluationProtocolError as error:
        raise NativeEvaluationError(str(error)) from error
    output = (
        case.optimization.plan.evaluation_root
        / "metrics"
        / "coverage"
        / "animation"
        / case.optimization.recipe.ablation
    )
    contract = output / "coverage_contract.json"
    coverage = output / "coverage.json"
    rows = output / "coverage_rows.csv"
    receipt_root = case.optimization.plan.evaluation_root / "_stage_receipts"
    log_root = case.optimization.plan.evaluation_root / "_logs"
    receipt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    command: list[str | Path] = [
        PYTHON,
        "-m",
        "emma.evaluation.coverage",
        "--case",
        case_key,
        "--run-id",
        run_id,
    ]
    _append_recipe_argument(command, recipe_id)
    stage_fingerprint = fingerprint(
        {
            "kind": "emms.native-animation-coverage-stage",
            "protocol_sha256": case.protocol_sha256,
            "edited_checkpoint_sha256": sha256(case.optimization.paths.final_checkpoint),
            "target_shape_sha256": sha256(case.optimization.inputs.target_param),
            "target_mesh_sha256": sha256(case.optimization.inputs.target_obj),
            "checkpoint_loader": checkpoint_loader_provenance(),
            "flame_identity": flame_identity_provenance(),
            "flame_motion": flame_motion_provenance(),
            "coverage_primitives": coverage_primitives_provenance(),
            "model_loader": model_loader_provenance(),
            "minicam": minicam_provenance(),
            "textured_mesh_renderer": textured_mesh_renderer_provenance(),
            "command": [str(value) for value in command],
        }
    )
    receipt = receipt_root / "animation-coverage.json"
    if stage_is_current(receipt, stage_fingerprint):
        try:
            verify_coverage_contract(contract)
        except CoverageError as error:
            raise NativeEvaluationError(str(error)) from error
        print("[EMMA-EVAL] stage=animation-coverage status=verified-skip", flush=True)
        return receipt
    if receipt.exists():
        raise NativeEvaluationError(f"stale Coverage stage receipt: {receipt}")
    environment = build_environment(
        run_id=_environment_run_id(run_id, recipe_id),
        gpu=gpu,
        output_root=case.optimization.plan.evaluation_root,
        bindings=_seed_bindings(case),
    )
    try:
        process = run_command(
            "animation-coverage",
            command,
            environment=environment,
            log_root=log_root,
            timeout=7200,
        )
        verify_coverage_contract(contract)
        publish_stage_receipt(
            receipt=receipt,
            stage_id="animation-coverage",
            recipe_fingerprint=stage_fingerprint,
            outputs=[contract, coverage, rows],
            processes=[process],
        )
    except (OptimizationProcessError, CoverageError) as error:
        raise NativeEvaluationError(str(error)) from error
    return receipt


__all__ = [
    "NativeEvaluationError",
    "run_native_coverage",
    "run_native_gcd",
    "run_native_image_metrics",
    "run_native_render",
    "run_native_source_render",
]
