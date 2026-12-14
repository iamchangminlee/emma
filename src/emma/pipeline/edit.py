"""Fit a target, compute its editability maps, and optimize the avatar."""

from __future__ import annotations

import os
from pathlib import Path

from emma.pipeline.inputs import EditPlan, load_supervision
from emma.runtime.release import implementation_fingerprint
from emma.preprocessing.workflow import run_target_preprocess
from emma.pipeline.editability import build_editability_maps
from emma.pipeline.morphing import morph_avatar


class FullWorkflowError(RuntimeError):
    """Raised when an existing run cannot be resumed without ambiguity."""


def edit_avatar(plan: EditPlan, *, gpu: int) -> Path:
    """Fit the target, compute editability maps, then optimize the avatar."""
    implementation = implementation_fingerprint()
    if plan.supervision_id != plan.run_id:
        print(f"[EMMA] Reading supervision from {plan.supervision_id}", flush=True)
    elif os.path.lexists(plan.preprocess_manifest):
        if plan.preprocess_manifest.is_symlink() or not plan.preprocess_manifest.is_file():
            raise FullWorkflowError(f"unsafe preprocess manifest: {plan.preprocess_manifest}")
        print(f"[EMMA-RUN] stage=prepare status=resume path={plan.preprocess_manifest}", flush=True)
    else:
        manifest = run_target_preprocess(plan, gpu=gpu)
        print(f"[EMMA-RUN] stage=prepare status=ok manifest={manifest}", flush=True)

    target = load_supervision(plan)
    maps = build_editability_maps(plan, target, gpu=gpu)
    if implementation_fingerprint() != implementation:
        raise FullWorkflowError("EMMA code changed while preparing this edit. Restart the command before fitting.")
    return morph_avatar(plan, target, maps, gpu=gpu)
