"""Refine SH0 and opacity on the visible surface while keeping FLAME binding fixed."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from emma.rendering.multiview import load_views
from emma.optimization.settings import FirstSurfaceRecipe
from emma.algorithms.morphing.surface import visibility
from emma.algorithms.morphing.surface.inputs import (
    FirstSurfaceError,
    checkpoint_iteration,
    enforce_invariants,
    freeze_validation_state,
    snapshot_invariant_state,
    validate_arguments,
    verify_source_timestep_motion,
)
from emma.algorithms.morphing.surface.optimization import (
    attach_selected_influence,
    prepare_surface_views,
    run_phase,
)


def refine_first_surface(arguments: argparse.Namespace, settings: FirstSurfaceRecipe) -> None:
    from optimization_full_gs_confidence_canonical_mvc import canonical_mvc_load_textured_obj

    from optimize_character import precompute_mv_pose_mesh_states

    validate_arguments(arguments, settings)
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joint_checkpoint = Path(arguments.joint_checkpoint)
    source_iteration = arguments.expected_source_iteration
    gaussians, items, selected_timestep = load_views(arguments, expected_iteration=source_iteration)
    verify_source_timestep_motion(
        gaussians, arguments.source_path, arguments.ga_timestep
    )
    visibility.detach_fixed_pose(gaussians)
    # Fitting visits the portrait first. Refinement visits side IDs 0–15, then the portrait.
    if len(items) != arguments.front_id + 1:
        raise FirstSurfaceError("expected all calibrated side views and the portrait")
    items = items[1:] + items[:1]

    device = gaussians.get_xyz.device
    pipeline = SimpleNamespace(
        debug=False,
        compute_cov3D_python=False,
        convert_SHs_python=False,
    )
    background = torch.ones(
        3, device=device, dtype=gaussians.get_xyz.dtype
    )
    textured_mesh = canonical_mvc_load_textured_obj(
        arguments.textured_mesh_obj, device=device
    )
    protect_mask = visibility.load_uv_mask_albedo(arguments.front_reliable_protect_mask, device)
    front_reference = (
        torch.from_numpy(
            np.asarray(
                Image.open(arguments.front_image).convert("RGB"),
                dtype=np.float32,
            )
        )
        .permute(2, 0, 1)
        .to(device=device)
        / 255.0
    )

    freeze_validation_state(gaussians, visibility.detach_fixed_pose)
    initial = snapshot_invariant_state(gaussians)
    pose_states, base_mesh_state = precompute_mv_pose_mesh_states(
        gaussians, items, selected_timestep,
    )
    records, selected, total_problem_pixels = prepare_surface_views(
        gaussians=gaussians, items=items, pose_states=pose_states, base_mesh_state=base_mesh_state,
        textured_mesh=textured_mesh, protect_mask=protect_mask,
        front_reference=front_reference, front_id=arguments.front_id, settings=settings,
        pipeline=pipeline,
    )
    total_rgb_pixels = attach_selected_influence(
        gaussians=gaussians, records=records, selected=selected, base_mesh_state=base_mesh_state,
        pipeline=pipeline, mass_epsilon=settings.mass_epsilon,
    )
    if total_rgb_pixels <= 0:
        raise FirstSurfaceError("selected stack has no stable-foreground RGB influence")

    # Accumulate all views before each step. Only the second phase updates opacity.
    for optimize_opacity in (False, True):
        run_phase(
            gaussians=gaussians, records=records, selected=selected, initial=initial,
            pipeline=pipeline, background=background, settings=settings, optimize_opacity=optimize_opacity,
            base_mesh_state=base_mesh_state, total_rgb_pixels=total_rgb_pixels,
            total_problem_pixels=total_problem_pixels,
        )
        enforce_invariants(
            "color and opacity" if optimize_opacity else "color",
            gaussians, initial, selected, allow_selected_opacity=optimize_opacity,
            max_opacity=settings.max_opacity,
        )

    joint_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save((gaussians.capture(), source_iteration), joint_checkpoint)
    if checkpoint_iteration(joint_checkpoint) != source_iteration:
        raise FirstSurfaceError("final checkpoint iteration changed")
