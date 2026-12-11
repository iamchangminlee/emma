"""Finish target appearance by optimizing only editable Gaussian SH0 color.

This is the EMMA implementation of the paper SH0 stage.
It supervises the 16 GA cameras plus the synthetic frontal camera in the
neutral state. Geometry, opacity, topology, binding and higher-order SH remain
frozen; only the route-approved SH0 coefficients receive gradients.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from emma.rendering.multiview import load_views
import torch.nn.functional as functional

from emma.algorithms.morphing.subdivision.select_parents import (
    _posed_view,
    _render_target_mesh,
    erode_foreground,
)
from emma.algorithms.morphing.surface.optimization import (
    cached_flame_pose_mesh_state,
    precompute_flame_pose_mesh_states,
)


class Sh0FinishError(RuntimeError):
    """Raised when the frozen SH0 scientific contract cannot be satisfied."""


def load_route(
    route_dir: Path,
    name: str,
    count: int,
    *,
    appended_default: float,
) -> torch.Tensor:
    """Load a bounded route, extending only an older base-length route."""

    path = route_dir / f"gaussian_{name}.npy"
    values = np.load(path, allow_pickle=False).astype(np.float32).reshape(-1)
    if values.size > count:
        raise Sh0FinishError(
            f"route {path} has N={values.size}, checkpoint has N={count}"
        )
    output = np.full(count, float(appended_default), dtype=np.float32)
    output[: values.size] = values
    return torch.from_numpy(np.clip(output, 0.0, 1.0))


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


def clamp_dc_to_rgb_range(
    features_dc: torch.Tensor, editable: torch.Tensor
) -> None:
    """Clamp active SH0 values to the representable RGB [0, 1] interval."""

    from utils.sh_utils import RGB2SH

    with torch.no_grad():
        lower = float(RGB2SH(torch.tensor(0.0, device=features_dc.device)))
        upper = float(RGB2SH(torch.tensor(1.0, device=features_dc.device)))
        active = editable.to(device=features_dc.device).reshape(-1) > 0
        count = min(int(active.numel()), int(features_dc.shape[0]))
        if count and bool(active[:count].any()):
            selected = features_dc[:count][active[:count]].clamp(lower, upper)
            features_dc[:count][active[:count]] = selected


def finish_sh0(arguments: argparse.Namespace) -> None:
    """Run the 17-view accumulated-gradient SH0 finishing stage."""

    from gaussian_renderer import render
    from local_renderer import Renderer as TexturedMeshRenderer
    from optimization_full_gs_confidence_canonical_mvc import (
        apply_view_flame_pose,
        canonical_mvc_load_textured_obj,
        render_gaussian_alpha_map,
    )

    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gaussians, multiview_items, selected_timestep = load_views(arguments)
    device = gaussians.get_xyz.device
    gaussian_count = int(gaussians.get_xyz.shape[0])
    route_dir = Path(arguments.route_dir)
    source_preservation = load_route(
        route_dir, "src_pres", gaussian_count, appended_default=0.0
    ).to(device)
    target_appearance = load_route(
        route_dir, "tgt_app", gaussian_count, appended_default=1.0
    ).to(device)
    editable_flat = editable_color_route(
        target_appearance=target_appearance,
        source_preservation=source_preservation,
        source_preservation_threshold=arguments.src_pres_hard_threshold,
    )
    editable = editable_flat.view(-1, 1, 1)

    textured_mesh = canonical_mvc_load_textured_obj(
        arguments.textured_mesh_obj, device=device
    )
    textured_mesh.auto_normal()
    mesh_renderer = TexturedMeshRenderer()
    pipeline = SimpleNamespace(
        debug=False, compute_cov3D_python=False, convert_SHs_python=False
    )
    background = torch.ones(3, device=device)

    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for view_index, (name, camera, _gt, pose, _confidence) in enumerate(
            multiview_items
        ):
            with _posed_view(gaussians, selected_timestep, pose):
                current_alpha = (
                    render_gaussian_alpha_map(gaussians, camera, pipeline)
                    .detach()
                    .float()
                    .clamp(0, 1)
                )
                target, target_alpha, _face_id = _render_target_mesh(
                    mesh_renderer, textured_mesh, gaussians, camera
                )
            if current_alpha.shape[-2:] != target_alpha.shape[-2:]:
                current_alpha = functional.interpolate(
                    current_alpha.unsqueeze(0),
                    size=target_alpha.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            foreground = (
                target_alpha[0] >= arguments.mesh_fg_threshold
            ) & (current_alpha[0] >= arguments.current_alpha_threshold)
            records.append(
                {
                    "view": camera,
                    "pose": pose,
                    "target": target.detach(),
                    "valid": erode_foreground(
                        foreground, arguments.boundary_margin
                    ),
                }
            )

    freeze_except_sh0(gaussians)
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

    optimizer = torch.optim.Adam(
        [{"params": [gaussians._features_dc], "lr": arguments.feature_lr}]
    )
    total_valid_pixels = sum(
        int(record["valid"].sum().item()) for record in records
    )
    for epoch in range(arguments.epochs):
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        epoch_pixels = 0
        for record in records:
            with cached_flame_pose_mesh_state(
                gaussians, record["pose_mesh_state"], base_mesh_state
            ):
                prediction = render(
                    record["view"], gaussians, pipeline, background
                )["render"]
                valid = record["valid"]
                count = int(valid.sum().item())
                if count == 0:
                    continue
                loss = (
                    prediction[:, valid] - record["target"][:, valid]
                ).abs().mean()
                (loss * (count / max(total_valid_pixels, 1))).backward()
            epoch_loss += float(loss.detach()) * count
            epoch_pixels += count
        if gaussians._features_dc.grad is None:
            raise Sh0FinishError("renderer produced no SH0 gradient")
        gaussians._features_dc.grad.mul_(editable)
        optimizer.step()
        clamp_dc_to_rgb_range(gaussians._features_dc, editable)
        mean_loss = epoch_loss / max(epoch_pixels, 1)
        print(
            f"[sh0] epoch {epoch + 1:02d}/{arguments.epochs:02d} "
            f"mean_l1={mean_loss:.6f}"
        )

    checkpoint_path = Path(arguments.save_checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        (gaussians.capture(), int(arguments.checkpoint_iteration)),
        checkpoint_path,
    )
