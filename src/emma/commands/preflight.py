"""Verify one EMMS case, release, dependency closure, and GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from emma.config.paths import StoragePaths
from emma.optimization.paper_recipe import resolve_execution_recipe
from emma.paths import EMMS_FINAL_PREFIX
from emma.pipeline.candidate_case import CandidateCaseError, plan_candidate_case
from emma.preprocessing.landmark_alignment import (
    LandmarkAlignmentError,
    load_fallback_policy,
    load_historical_affine_policy,
)
from emma.runtime.release import (
    ReleaseVerificationError,
    verify_release,
)
from emma.runtime.dependency_lock import (
    DependencyLockError,
    verify_scientific_dependencies,
)
from emma.runtime.captured_environment import (
    CapturedEnvironmentError,
    verify_flux2_runtime,
    verify_ga_preprocess_runtime,
    verify_vhap_preprocess_runtime,
)
from emma.runtime.preprocess_assets import PreprocessAssetError, verify_preprocess_assets
from emma.runtime.scientific_smoke import ScientificSmokeError, run_scientific_smoke


class PreflightError(RuntimeError):
    """Raised when a requested execution cannot start from the pinned runtime."""


def _verify_python() -> Path:
    expected = EMMS_FINAL_PREFIX / "bin" / "python"
    if not expected.is_file() or expected.parent.parent.is_symlink():
        raise PreflightError(f"unified EMMS environment is missing: {expected}")
    if Path(sys.executable).resolve() != expected.resolve():
        raise PreflightError(
            f"preflight must run with the pinned EMMS Python: {expected}"
        )
    return expected


def inspect_preflight(
    *, case_key: str, run_id: str, gpu: int, gpu_smoke: bool = True
) -> dict[str, Any]:
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise PreflightError("gpu must be a non-negative integer")
    expected_python = _verify_python()
    dependencies = verify_scientific_dependencies()
    preprocess_assets = verify_preprocess_assets()
    landmark_policy = load_fallback_policy()
    historical_affine_policy = load_historical_affine_policy()
    ga_runtime = verify_ga_preprocess_runtime()
    vhap_runtime = verify_vhap_preprocess_runtime()
    flux2_runtime = verify_flux2_runtime()
    release = verify_release()
    plan = plan_candidate_case(case_key=case_key, run_id=run_id)
    storage = StoragePaths.production().for_run(run_id)
    recipe = resolve_execution_recipe()
    smoke_receipt = run_scientific_smoke(gpu=gpu) if gpu_smoke else None
    return {
        "schema_version": 1,
        "kind": "emms.execution-preflight",
        "status": "passed",
        "case": plan.case.legacy_case_key,
        "run_id": run_id,
        "gpu": gpu,
        "python": str(expected_python),
        "recipe_id": recipe.recipe_id,
        "recipe_fingerprint": recipe.fingerprint,
        "dependency_runtime": str(dependencies.scientific_runtime),
        "dependency_tree_sha256": dependencies.tree_sha256,
        "target_preprocess": {
            "asset_tree_sha256": preprocess_assets.tree_sha256,
            "landmark_fallback_policy_sha256": landmark_policy.sha256,
            "historical_landmark_affine_policy_sha256": (
                historical_affine_policy.sha256
            ),
            "ga": {
                "root": str(ga_runtime.root),
                "manifest_sha256": ga_runtime.manifest_sha256,
            },
            "vhap": {
                "root": str(vhap_runtime.root),
                "manifest_sha256": vhap_runtime.manifest_sha256,
            },
            "flux2": {
                "root": str(flux2_runtime.root),
                "manifest_sha256": flux2_runtime.manifest_sha256,
            },
        },
        "release": release,
        "input_record_count": len(plan.records),
        "preprocess_manifest": str(plan.preprocess_manifest),
        "write_roots": [str(path) for path in storage.write_roots],
        "gpu_smoke_receipt": str(smoke_receipt) if smoke_receipt else None,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, prog="emma preflight")
    parser.add_argument("--case", required=True, dest="case_key")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--skip-gpu-smoke",
        action="store_true",
        help="verify contracts only; do not execute the isolated CUDA extension smoke",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = inspect_preflight(
            case_key=args.case_key,
            run_id=args.run_id,
            gpu=args.gpu,
            gpu_smoke=not args.skip_gpu_smoke,
        )
    except (
        CandidateCaseError,
        CapturedEnvironmentError,
        DependencyLockError,
        LandmarkAlignmentError,
        PreprocessAssetError,
        ScientificSmokeError,
        ReleaseVerificationError,
        PreflightError,
    ) as error:
        print(f"[EMMA-PREFLIGHT-ERROR] {error}")
        return 2
    print(json.dumps(report, sort_keys=True, indent=2))
    print(
        f"[EMMA-PREFLIGHT-OK] case={report['case']} run_id={report['run_id']} "
        f"gpu={report['gpu']}"
    )
    return 0


__all__ = ["PreflightError", "build_parser", "inspect_preflight", "main"]
