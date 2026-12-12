"""Refine editable SH0 color on the neutral views with all other attributes fixed."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from emma.algorithms.morphing.routes.materialize import load_scalar_map
from emma.rendering.multiview import cached_flame_pose_mesh_state, color_targets, load_views


class Sh0FinishError(RuntimeError):
    """Raised when the frozen SH0 scientific contract cannot be satisfied."""


def editable_color_route(
    *,
    target_appearance: torch.Tensor,
    source_preservation: torch.Tensor,
    source_preservation_threshold: float,
) -> torch.Tensor:
    """Return the exact paper SH0 gradient multiplier."""

    if target_appearance.shape != source_preservation.shape:
        raise Sh0FinishError("target and source routes must have the same shape")
    return target_appearance * (
        source_preservation < source_preservation_threshold
    ).to(dtype=target_appearance.dtype)


def freeze_except_sh0(gaussians: Any) -> None:
    """Freeze every learned Gaussian field except the DC color coefficient."""

    for name in ("_xyz", "_opacity", "_scaling", "_rotation"):
        parameter = getattr(gaussians, name, None)
        if parameter is not None:
            parameter.requires_grad_(False)
    for name in (
        "face_center",
        "face_scaling",
        "face_orien_mat",
        "face_orien_quat",
    ):
        value = getattr(gaussians, name, None)
        if value is not None:
            setattr(gaussians, name, value.detach())
    gaussians._features_dc.requires_grad_(True)
    gaussians._features_rest.requires_grad_(False)


def finish_sh0(arguments: argparse.Namespace) -> None:
    """Run the 17-view accumulated-gradient SH0 finishing stage."""

    from gaussian_renderer import render
    from optimize_character import precompute_mv_pose_mesh_states
    from utils.sh_utils import RGB2SH

    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gaussians, multiview_items, selected_timestep = load_views(arguments)
    device = gaussians.get_xyz.device
    gaussian_count = int(gaussians.get_xyz.shape[0])
    route_dir = Path(arguments.route_dir)
    source_preservation = torch.from_numpy(load_scalar_map(
        route_dir / "gaussian_src_pres.npy", gaussian_count,
    ).clip(0, 1)).to(device)
    target_appearance = torch.from_numpy(load_scalar_map(
        route_dir / "gaussian_tgt_app.npy", gaussian_count,
    ).clip(0, 1)).to(device)
    editable_flat = editable_color_route(
        target_appearance=target_appearance,
        source_preservation=source_preservation,
        source_preservation_threshold=arguments.src_pres_hard_threshold,
    )
    editable = editable_flat.view(-1, 1, 1)

    pipeline = SimpleNamespace(
        debug=False, compute_cov3D_python=False, convert_SHs_python=False
    )
    background = torch.ones(3, device=device)

    freeze_except_sh0(gaussians)
    states, base_mesh_state = precompute_mv_pose_mesh_states(
        gaussians, multiview_items, selected_timestep,
    )
    records = color_targets(
        gaussians, multiview_items, states, base_mesh_state, pipeline,
        arguments.textured_mesh_obj, arguments,
    )
    views = [
        (record, state, int(record["valid"].sum().item()))
        for record, state in zip(records, states, strict=True)
    ]
    total_valid_pixels = sum(pixels for _, _, pixels in views)
    if not total_valid_pixels:
        raise Sh0FinishError("no view contains valid SH0 target pixels")
    views = [(record, state, pixels / total_valid_pixels) for record, state, pixels in views if pixels]
    active = editable_flat > 0
    lower, upper = (float(RGB2SH(torch.tensor(value, device=device))) for value in (0.0, 1.0))
    features_dc = gaussians._features_dc
    optimizer = torch.optim.Adam([features_dc], lr=arguments.feature_lr)

    for epoch in range(arguments.epochs):
        optimizer.zero_grad(set_to_none=True)
        for record, state, view_weight in views:
            with cached_flame_pose_mesh_state(gaussians, state, base_mesh_state):
                prediction = render(record["view"], gaussians, pipeline, background)["render"]
                valid = record["valid"]
                loss = (prediction[:, valid] - record["target"][:, valid]).abs().mean()
                (loss * view_weight).backward()
        if gaussians._features_dc.grad is None:
            raise Sh0FinishError("renderer produced no SH0 gradient")
        gaussians._features_dc.grad.mul_(editable)
        optimizer.step()
        with torch.no_grad():
            features_dc[active] = features_dc[active].clamp(lower, upper)
        print(f"[sh0] epoch {epoch + 1:02d}/{arguments.epochs:02d} views={len(views)}", flush=True)

    checkpoint_path = Path(arguments.save_checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        (gaussians.capture(), int(arguments.checkpoint_iteration)),
        checkpoint_path,
    )
