"""Fit a target, compute its editability maps, and optimize the avatar."""

from __future__ import annotations

import os
from pathlib import Path

from emma.pipeline.candidate_case import (
    plan_candidate_case,
    verify_prepared_candidate_case,
)
from emma.preprocessing.workflow import run_target_preprocess
from emma.pipeline.native_map import (
    run_native_map,
    verify_native_map_manifest,
)
from emma.pipeline.native_optimization import run_native_optimization


class FullWorkflowError(RuntimeError):
    """Raised when an existing run cannot be resumed without ambiguity."""


def _safe_existing_file(path: Path, *, label: str) -> bool:
    if not os.path.lexists(path):
        return False
    if not path.is_file() or path.is_symlink():
        raise FullWorkflowError(f"unsafe existing {label}: {path}")
    return True


def _safe_existing_directory(path: Path, *, label: str) -> bool:
    if not os.path.lexists(path):
        return False
    if not path.is_dir() or path.is_symlink():
        raise FullWorkflowError(f"unsafe existing {label}: {path}")
    return True


def _verified_skip(label: str, path: Path) -> None:
    print(f"[EMMA-RUN] stage={label} status=resume path={path}", flush=True)


def _prepare_target_and_maps(*, case_key: str, run_id: str, gpu: int) -> None:
    """Prepare the target and maps, reusing verified outputs."""

    plan = plan_candidate_case(
        case_key=case_key,
        run_id=run_id,
    )
    if _safe_existing_file(plan.preprocess_manifest, label="preprocess manifest"):
        verify_prepared_candidate_case(plan)
        _verified_skip("prepare", plan.preprocess_manifest)
    else:
        manifest = run_target_preprocess(plan, gpu=gpu)
        print(f"[EMMA-RUN] stage=prepare status=ok manifest={manifest}", flush=True)

    if _safe_existing_directory(plan.map_root, label="map root"):
        manifest = plan.map_root / "map_manifest.json"
        if not _safe_existing_file(manifest, label="map manifest"):
            raise FullWorkflowError(
                "map output is incomplete and cannot be overwritten safely; "
                f"use a new run id or inspect {plan.map_root}"
            )
        verify_native_map_manifest(
            manifest,
            run_id=run_id,
        )
        _verified_skip("map", manifest)
    else:
        manifest = run_native_map(
            case_key=case_key,
            run_id=run_id,
            gpu=gpu,
        )
        print(f"[EMMA-RUN] stage=map status=ok manifest={manifest}", flush=True)


def edit_avatar(*, case_key: str, run_id: str, gpu: int) -> Path:
    """Fit the target, build the editability maps and save the optimized avatar."""
    _prepare_target_and_maps(case_key=case_key, run_id=run_id, gpu=gpu)

    optimization_manifest = run_native_optimization(
        case_key=case_key,
        run_id=run_id,
        gpu=gpu,
    )
    print(
        "[EMMA-RUN] stage=optimize-final status=ok "
        f"manifest={optimization_manifest}",
        flush=True,
    )

    return optimization_manifest
