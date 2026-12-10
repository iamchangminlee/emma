"""Refine the exact current first-surface stack with fixed topology.

This is the native EMMS implementation of the approved Full V11 A20/B20
finish. Selection is the union of positive differentiable-rasterizer mass
from the current target-mesh surface into fixed low-alpha interior pixels.
Phase A updates selected SH0 only. Phase B updates the same SH0 plus selected
opacity, which may only increase and is capped at 0.995.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import torch

from emma.algorithms.flame_pose_cache import precompute_flame_pose_mesh_states
from emma.algorithms.first_surface_artifacts import (
    build_summary,
    save_checkpoint,
    write_selection_artifact,
)
from emma.algorithms.first_surface_contract import (
    FirstSurfaceError,
    checkpoint_iteration,
    load_backend_arguments,
    validate_arguments,
)
from emma.algorithms.first_surface_invariants import (
    enforce_invariants,
    freeze_validation_state,
    invariant_report,
    snapshot_invariant_state,
)
from emma.algorithms.first_surface_optimization import (
    project_trainable_state,
    run_phase,
    write_history,
)
from emma.algorithms.first_surface_views import (
    attach_selected_influence,
    build_metrics,
    build_records,
    capture_render_state,
    select_surface_stack,
)
from emma.algorithms.parent_selector import (
    _camera_id,
    _load_gaussian_model,
)


def _backend() -> SimpleNamespace:
    """Resolve the detached GA renderer backend only during scientific runs."""

    from gaussian_renderer import render
    from local_renderer import Renderer as TexturedMeshRenderer
    from optimization_full_gs_confidence_canonical_mvc import (
        apply_view_flame_pose,
        build_ga_scene_multiview_items,
        canonical_mvc_load_textured_obj,
    )
    from ems4d.analysis.diagnose_front_surface_transmittance import (
        classify_gaussian_centers,
        ndc_to_camera_depth,
        render_target_mesh,
    )
    from ems4d.analysis.diagnose_ray_contributor_color_conflict import (
        contributor_moments,
        load_uv_mask_albedo,
    )
    from ems4d.analysis.render_route_maps import verify_source_timestep_motion
    from ems4d.analysis.validate_front_surface_owner_opacity_floor import (
        depth_discontinuity_mask,
        detach_fixed_pose,
        erode,
        render_contribution_alpha,
    )

    return SimpleNamespace(
        render=render,
        TexturedMeshRenderer=TexturedMeshRenderer,
        apply_view_flame_pose=apply_view_flame_pose,
        build_ga_scene_multiview_items=build_ga_scene_multiview_items,
        canonical_mvc_load_textured_obj=canonical_mvc_load_textured_obj,
        classify_gaussian_centers=classify_gaussian_centers,
        ndc_to_camera_depth=ndc_to_camera_depth,
        render_target_mesh=render_target_mesh,
        contributor_moments=contributor_moments,
        load_uv_mask_albedo=load_uv_mask_albedo,
        verify_source_timestep_motion=verify_source_timestep_motion,
        depth_discontinuity_mask=depth_discontinuity_mask,
        detach_fixed_pose=detach_fixed_pose,
        erode=erode,
        render_contribution_alpha=render_contribution_alpha,
    )


def refine_first_surface(arguments: argparse.Namespace) -> dict[str, Any]:
    """Run the approved fixed-topology first-surface A20/B20 stage."""

    validate_arguments(arguments)
    backend = _backend()
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.json"
    color_checkpoint = Path(arguments.color_checkpoint)
    joint_checkpoint = Path(arguments.joint_checkpoint)
    source_iteration = checkpoint_iteration(arguments.checkpoint)
    if source_iteration != arguments.expected_source_iteration:
        raise FirstSurfaceError("source checkpoint iteration changed")

    load_arguments = load_backend_arguments(arguments, output_dir)
    model_arguments = argparse.Namespace(
        checkpoint=arguments.checkpoint,
        source_path=arguments.source_path,
        output_dir=str(output_dir),
        vhap_param=arguments.vhap_param,
    )
    gaussians, scene = _load_gaussian_model(model_arguments)
    flame_timestep = backend.verify_source_timestep_motion(
        gaussians, arguments.source_path, arguments.ga_timestep
    )
    gaussians.select_mesh_by_timestep(arguments.ga_timestep)
    backend.detach_fixed_pose(gaussians)
    items, selected_timestep = backend.build_ga_scene_multiview_items(
        scene, load_arguments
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
    gaussian_count = int(gaussians.get_xyz.shape[0])
    pipeline = SimpleNamespace(
        debug=False,
        compute_cov3D_python=False,
        convert_SHs_python=False,
    )
    background = torch.ones(
        3, device=device, dtype=gaussians.get_xyz.dtype
    )
    textured_mesh = backend.canonical_mvc_load_textured_obj(
        arguments.textured_mesh_obj, device=device
    )
    textured_mesh.auto_normal()
    front_reliable_mesh = SimpleNamespace(
        f=textured_mesh.f,
        vt=textured_mesh.vt,
        ft=textured_mesh.ft,
        albedo=backend.load_uv_mask_albedo(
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

    freeze_validation_state(gaussians, backend.detach_fixed_pose)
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
        background=background,
        backend=backend,
    )
    total_problem_pixels = sum(
        int(record["problem"].sum().item()) for record in records
    )
    if total_problem_pixels <= 0:
        raise FirstSurfaceError(
            "no stable target-mesh interior low-alpha pixel was detected"
        )
    (
        selected,
        per_camera_mass,
        per_camera_membership,
        conservation,
    ) = select_surface_stack(
        gaussians=gaussians,
        records=records,
        timestep=selected_timestep,
        pipeline=pipeline,
        arguments=arguments,
        backend=backend,
    )
    aggregate_mass = per_camera_mass.sum(dim=0)
    selected_view_count = (
        per_camera_mass > arguments.mass_epsilon
    ).sum(dim=0)
    dropped_numeric_mass = float(aggregate_mass[~selected].sum().item())
    attach_selected_influence(
        gaussians=gaussians,
        records=records,
        selected=selected,
        timestep=selected_timestep,
        pipeline=pipeline,
        mass_epsilon=arguments.mass_epsilon,
        backend=backend,
    )
    gradient_update_selection = (
        torch.ones_like(selected)
        if arguments.disable_gradient_modulation
        else selected
    )
    pose_mesh_states, base_mesh_state = precompute_flame_pose_mesh_states(
        gaussians,
        selected_timestep,
        (record["pose"] for record in records),
        backend.apply_view_flame_pose,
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

    selection_path = output_dir / "selection_arrays.npz"
    write_selection_artifact(
        path=selection_path,
        selected=selected,
        aggregate_mass=aggregate_mass,
        per_camera_mass=per_camera_mass,
        per_camera_membership=per_camera_membership,
        selected_view_count=selected_view_count,
        mass_epsilon=arguments.mass_epsilon,
        records=records,
    )
    baseline_state = {
        int(record["camera_id"]): {
            "rgb": record["baseline"],
            "surface_alpha": record["surface_alpha_before"],
        }
        for record in records
    }
    phase_a_history: list[dict[str, Any]] = []
    phase_b_history: list[dict[str, Any]] = []
    write_history(history_path, phase_a_history, phase_b_history)
    run_phase(
        phase="phase_a_color_only",
        gaussians=gaussians,
        records=records,
        selected=gradient_update_selection,
        initial=initial,
        pipeline=pipeline,
        background=background,
        epochs=arguments.phase_a_epochs,
        sh0_lr=arguments.phase_a_sh0_lr,
        opacity_lr=0.0,
        optimize_opacity=False,
        rgb_weight=arguments.rgb_weight,
        coverage_weight=arguments.coverage_weight,
        alpha_floor=arguments.alpha_floor,
        max_opacity=arguments.max_opacity,
        phase_a_history=phase_a_history,
        phase_b_history=phase_b_history,
        history_path=history_path,
        base_mesh_state=base_mesh_state,
        backend=backend,
    )
    color_invariants = invariant_report(
        gaussians,
        initial,
        gradient_update_selection,
        allow_selected_opacity=False,
        max_opacity=arguments.max_opacity,
    )
    enforce_invariants("Phase A", color_invariants)
    color_state = capture_render_state(
        gaussians=gaussians,
        records=records,
        timestep=selected_timestep,
        pipeline=pipeline,
        background=background,
        backend=backend,
    )
    save_checkpoint(gaussians, color_checkpoint, source_iteration)

    run_phase(
        phase="phase_b_joint",
        gaussians=gaussians,
        records=records,
        selected=gradient_update_selection,
        initial=initial,
        pipeline=pipeline,
        background=background,
        epochs=arguments.phase_b_epochs,
        sh0_lr=arguments.phase_b_sh0_lr,
        opacity_lr=arguments.phase_b_opacity_lr,
        optimize_opacity=True,
        rgb_weight=arguments.rgb_weight,
        coverage_weight=arguments.coverage_weight,
        alpha_floor=arguments.alpha_floor,
        max_opacity=arguments.max_opacity,
        phase_a_history=phase_a_history,
        phase_b_history=phase_b_history,
        history_path=history_path,
        base_mesh_state=base_mesh_state,
        backend=backend,
    )
    joint_invariants = invariant_report(
        gaussians,
        initial,
        gradient_update_selection,
        allow_selected_opacity=True,
        max_opacity=arguments.max_opacity,
    )
    enforce_invariants("Phase B", joint_invariants)
    joint_state = capture_render_state(
        gaussians=gaussians,
        records=records,
        timestep=selected_timestep,
        pipeline=pipeline,
        background=background,
        backend=backend,
    )
    save_checkpoint(gaussians, joint_checkpoint, source_iteration)
    metrics = build_metrics(
        records,
        {
            "baseline": baseline_state,
            "color_only": color_state,
            "joint": joint_state,
        },
        arguments.alpha_floor,
    )
    print("[EMMS] omitted first-surface diagnostic PNG/HTML output")

    final_iteration = checkpoint_iteration(joint_checkpoint)
    if final_iteration != source_iteration:
        raise FirstSurfaceError("final checkpoint iteration changed")
    summary = build_summary(
        arguments=arguments,
        source_iteration=source_iteration,
        final_iteration=final_iteration,
        flame_timestep=flame_timestep,
        selected_timestep=selected_timestep,
        loaded_camera_ids=loaded_camera_ids,
        gaussian_count=gaussian_count,
        selected=selected,
        gradient_update_selection=gradient_update_selection,
        dropped_numeric_mass=dropped_numeric_mass,
        conservation=conservation,
        records=records,
        total_problem_pixels=total_problem_pixels,
        total_rgb_pixels=total_rgb_pixels,
        color_invariants=color_invariants,
        joint_invariants=joint_invariants,
        metrics=metrics,
        selection_path=selection_path,
        history_path=history_path,
        color_checkpoint=color_checkpoint,
        joint_checkpoint=joint_checkpoint,
        output_dir=output_dir,
    )
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if not summary_path.is_file() or summary_path.stat().st_size <= 0:
        raise FirstSurfaceError(f"summary was not written: {summary_path}")
    print(json.dumps(summary["artifacts"], indent=2, sort_keys=True))
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-path", required=True)
    parser.add_argument("--vhap-param", required=True)
    parser.add_argument("--front-image", required=True)
    parser.add_argument("--front-reliable-protect-mask", required=True)
    parser.add_argument("--textured-mesh-obj", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--template-mesh",
        default=os.environ.get("GSEDIT_TEMPLATE_OBJ", ""),
    )
    parser.add_argument("--color-checkpoint", required=True)
    parser.add_argument("--joint-checkpoint", required=True)
    parser.add_argument("--camera-ids", default="0-15")
    parser.add_argument("--front-id", type=int, default=8)
    parser.add_argument("--front-camera-json", default="")
    parser.add_argument("--front-motion-npz", default="")
    parser.add_argument(
        "--front-motion-fields",
        default="translation,rotation,neck_pose,jaw_pose,eyes_pose,expr",
    )
    parser.add_argument("--side-motion-npz", default="")
    parser.add_argument(
        "--side-motion-fields",
        default="translation,rotation,neck_pose,jaw_pose,eyes_pose,expr",
    )
    parser.add_argument("--ga-timestep", type=int, default=0)
    parser.add_argument("--expected-source-iteration", type=int, default=400)
    parser.add_argument(
        "--required-source-run-tag",
        default="integrated_capacity_joint_v2_targetinit_sh0",
    )
    parser.add_argument("--phase-a-epochs", type=int, default=20)
    parser.add_argument("--phase-b-epochs", type=int, default=20)
    parser.add_argument("--phase-a-sh0-lr", type=float, default=0.01)
    parser.add_argument("--phase-b-sh0-lr", type=float, default=0.005)
    parser.add_argument("--phase-b-opacity-lr", type=float, default=0.02)
    parser.add_argument("--rgb-weight", type=float, default=1.0)
    parser.add_argument("--coverage-weight", type=float, default=1.0)
    parser.add_argument("--alpha-floor", type=float, default=0.97)
    parser.add_argument("--min-deficit", type=float, default=0.03)
    parser.add_argument("--surface-depth-band", type=float, default=0.04)
    parser.add_argument("--max-local-depth-range", type=float, default=0.02)
    parser.add_argument("--mesh-fg-threshold", type=float, default=0.98)
    parser.add_argument("--boundary-margin", type=int, default=6)
    parser.add_argument("--front-reliable-threshold", type=float, default=0.50)
    parser.add_argument("--mass-epsilon", type=float, default=0.0)
    parser.add_argument(
        "--max-mass-conservation-relative-error",
        type=float,
        default=1.0e-4,
    )
    parser.add_argument("--max-opacity", type=float, default=0.995)
    parser.add_argument("--disable-gradient-modulation", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    refine_first_surface(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "FirstSurfaceError",
    "build_metrics",
    "checkpoint_iteration",
    "invariant_report",
    "main",
    "parse_args",
    "project_trainable_state",
    "refine_first_surface",
    "select_surface_stack",
    "validate_arguments",
]
