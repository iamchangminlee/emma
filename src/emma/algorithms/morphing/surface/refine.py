"""Refine SH0 and opacity on the visible surface while keeping FLAME binding fixed."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from emma.algorithms.morphing.subdivision.select_parents import (
    _camera_id,
)
from emma.rendering.multiview import camera_options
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
    build_records,
    precompute_flame_pose_mesh_states,
    run_phase,
    select_surface_stack,
)


def refine_first_surface(arguments: argparse.Namespace) -> None:
    from optimization_full_gs_confidence_canonical_mvc import (
        apply_view_flame_pose,
        build_ga_scene_multiview_items,
        canonical_mvc_load_textured_obj,
    )

    validate_arguments(arguments)
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joint_checkpoint = Path(arguments.joint_checkpoint)
    source_iteration = checkpoint_iteration(arguments.checkpoint)
    if source_iteration != arguments.expected_source_iteration:
        raise FirstSurfaceError("source checkpoint iteration changed")

    from emma.rendering.model import load_gaussian_model

    options = camera_options(arguments)
    gaussians, scene = load_gaussian_model(options)
    verify_source_timestep_motion(
        gaussians, arguments.source_path, arguments.ga_timestep
    )
    gaussians.select_mesh_by_timestep(arguments.ga_timestep)
    visibility.detach_fixed_pose(gaussians)
    items, selected_timestep = build_ga_scene_multiview_items(
        scene, options
    )
    indexed_items = [
        (
            arguments.front_id
            if item[0].startswith("extra_front_")
            else _camera_id(item[0], fallback),
            item,
        )
        for fallback, item in enumerate(items)
    ]
    loaded_camera_ids = [camera_number for camera_number, _ in indexed_items]
    expected_camera_ids = list(range(16)) + (
        [arguments.front_id] if arguments.front_camera_json else []
    )
    if (
        len(loaded_camera_ids) != len(expected_camera_ids)
        or sorted(loaded_camera_ids) != sorted(expected_camera_ids)
    ):
        raise FirstSurfaceError(
            f"expected cameras {expected_camera_ids}, loaded {loaded_camera_ids}"
        )
    indexed_items.sort(key=lambda pair: pair[0])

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
    textured_mesh.auto_normal()
    front_reliable_mesh = SimpleNamespace(
        f=textured_mesh.f,
        vt=textured_mesh.vt,
        ft=textured_mesh.ft,
        albedo=visibility.load_uv_mask_albedo(
            arguments.front_reliable_protect_mask, device
        ),
    )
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
    records = build_records(
        gaussians=gaussians,
        indexed_items=indexed_items,
        timestep=selected_timestep,
        textured_mesh=textured_mesh,
        front_reliable_mesh=front_reliable_mesh,
        front_reference=front_reference,
        arguments=arguments,
        pipeline=pipeline,
    )
    total_problem_pixels = sum(
        int(record["problem"].sum().item()) for record in records
    )
    if total_problem_pixels <= 0:
        raise FirstSurfaceError(
            "no stable target-mesh interior low-alpha pixel was detected"
        )
    selected = select_surface_stack(
        gaussians=gaussians,
        records=records,
        timestep=selected_timestep,
        pipeline=pipeline,
        arguments=arguments,
    )
    attach_selected_influence(
        gaussians=gaussians,
        records=records,
        selected=selected,
        timestep=selected_timestep,
        pipeline=pipeline,
        mass_epsilon=arguments.mass_epsilon,
    )
    pose_mesh_states, base_mesh_state = precompute_flame_pose_mesh_states(
        gaussians,
        selected_timestep,
        (record["pose"] for record in records),
        apply_view_flame_pose,
    )
    for record, pose_mesh_state in zip(
        records, pose_mesh_states, strict=True
    ):
        record["pose_mesh_state"] = pose_mesh_state
    total_rgb_pixels = sum(
        int(record["rgb_pixels"].sum().item()) for record in records
    )
    if total_rgb_pixels <= 0:
        raise FirstSurfaceError(
            "selected stack has no stable-foreground RGB influence"
        )

    # Accumulate all views before each step. Only the second phase updates opacity.
    phases = (
        ("color", arguments.phase_a_epochs, arguments.phase_a_sh0_lr, 0.0, False),
        ("color and opacity", arguments.phase_b_epochs, arguments.phase_b_sh0_lr, arguments.phase_b_opacity_lr, True),
    )
    for phase, epochs, sh0_lr, opacity_lr, optimize_opacity in phases:
        run_phase(
            phase=phase, gaussians=gaussians, records=records, selected=selected,
            initial=initial, pipeline=pipeline, background=background,
            epochs=epochs, sh0_lr=sh0_lr, opacity_lr=opacity_lr,
            optimize_opacity=optimize_opacity, rgb_weight=arguments.rgb_weight,
            coverage_weight=arguments.coverage_weight, alpha_floor=arguments.alpha_floor,
            max_opacity=arguments.max_opacity, base_mesh_state=base_mesh_state,
            total_rgb_pixels=total_rgb_pixels, total_problem_pixels=total_problem_pixels,
        )
        enforce_invariants(
            phase, gaussians, initial, selected, allow_selected_opacity=optimize_opacity,
            max_opacity=arguments.max_opacity,
        )

    joint_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save((gaussians.capture(), source_iteration), joint_checkpoint)
    if checkpoint_iteration(joint_checkpoint) != source_iteration:
        raise FirstSurfaceError("final checkpoint iteration changed")
