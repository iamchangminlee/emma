"""Fit a target, compute its editability maps, and optimize the avatar."""

from __future__ import annotations

import os
from pathlib import Path

from emma.pipeline.inputs import (
    plan_edit,
    verify_prepared_inputs,
)
from emma.preprocessing.workflow import run_target_preprocess
from emma.pipeline.editability import (
    build_editability_maps,
    verify_map_manifest,
)
from emma.pipeline.morphing import morph_avatar


class FullWorkflowError(RuntimeError):
    """Raised when an existing run cannot be resumed without ambiguity."""


def edit_avatar(*, case_key: str, run_id: str, gpu: int) -> Path:
    """Fit the target, compute editability maps, then optimize the avatar."""
    plan = plan_edit(case_key=case_key, run_id=run_id)
    if os.path.lexists(plan.preprocess_manifest):
        if plan.preprocess_manifest.is_symlink() or not plan.preprocess_manifest.is_file():
            raise FullWorkflowError(f"unsafe preprocess manifest: {plan.preprocess_manifest}")
        verify_prepared_inputs(plan)
        print(f"[EMMA-RUN] stage=prepare status=resume path={plan.preprocess_manifest}", flush=True)
    else:
        manifest = run_target_preprocess(plan, gpu=gpu)
        print(f"[EMMA-RUN] stage=prepare status=ok manifest={manifest}", flush=True)

    if os.path.lexists(plan.map_root):
        if plan.map_root.is_symlink() or not plan.map_root.is_dir():
            raise FullWorkflowError(f"unsafe map directory: {plan.map_root}")
        manifest = plan.map_root / "map_manifest.json"
        if not manifest.is_file() or manifest.is_symlink():
            raise FullWorkflowError(
                "map output is incomplete and cannot be overwritten safely; "
                f"use a new run id or inspect {plan.map_root}"
            )
        verify_map_manifest(manifest, run_id=run_id)
        print(f"[EMMA-RUN] stage=map status=resume path={manifest}", flush=True)
    else:
        manifest = build_editability_maps(
            case_key=case_key,
            run_id=run_id,
            gpu=gpu,
        )
        print(f"[EMMA-RUN] stage=map status=ok manifest={manifest}", flush=True)

    return morph_avatar(case_key=case_key, run_id=run_id, gpu=gpu)
