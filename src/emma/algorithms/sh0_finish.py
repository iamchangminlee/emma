"""Finish target appearance by optimizing only editable Gaussian SH0 color.

This is the native EMMS implementation of the approved Full V11 SH0 stage.
It supervises the 16 GA cameras plus the synthetic frontal camera in the
neutral state. Geometry, opacity, topology, binding and higher-order SH remain
frozen; only the route-approved SH0 coefficients receive gradients.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional

from emma.algorithms.flame_pose_cache import (
    cached_flame_pose_mesh_state,
    precompute_flame_pose_mesh_states,
)
from emma.algorithms.parent_selector import (
    _camera_id,
    _load_gaussian_model,
    _posed_view,
    _render_target_mesh,
    erode_foreground,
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
    """Return the exact Full V11 SH0 gradient multiplier."""

    if target_appearance.shape != source_preservation.shape:
        raise Sh0FinishError("target and source routes must have the same shape")
    return target_appearance * (
        source_preservation < source_preservation_threshold
    ).to(dtype=target_appearance.dtype)


def optimization_color_route(
    *,
    target_appearance: torch.Tensor,
    source_preservation: torch.Tensor,
    source_preservation_threshold: float,
    gradient_modulation: bool,
) -> torch.Tensor:
    """Select Full spatial modulation or the historical uniform ablation."""

    if gradient_modulation:
        return editable_color_route(
            target_appearance=target_appearance,
            source_preservation=source_preservation,
            source_preservation_threshold=source_preservation_threshold,
        )
    if target_appearance.shape != source_preservation.shape:
        raise Sh0FinishError("target and source routes must have the same shape")
    return torch.ones_like(target_appearance)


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


def _load_arguments(arguments: argparse.Namespace, output_dir: Path) -> Any:
    return SimpleNamespace(
        checkpoint=arguments.checkpoint,
        source_path=arguments.source_path,
        out_dir=str(output_dir),
        vhap_param=arguments.vhap_param,
        vhap_template_mesh="",
        flame_motion_source_dir="",
        flame_motion_fields="",
        ga_mv_camera_ids=arguments.camera_ids,
        ga_mv_timestep=arguments.ga_timestep,
        ga_mv_front_camera_ids=(
            "" if arguments.front_camera_json else str(arguments.front_id)
        ),
        ga_mv_front_gt_path=arguments.front_image,
        ga_mv_extra_front_camera_json=arguments.front_camera_json,
        ga_mv_front_motion_npz=arguments.front_motion_npz,
        ga_mv_front_motion_fields=arguments.front_motion_fields,
        ga_mv_side_motion_npz=arguments.side_motion_npz,
        ga_mv_side_motion_fields=arguments.side_motion_fields,
        white_background=True,
    )


def finish_sh0(arguments: argparse.Namespace) -> dict[str, Any]:
    """Run the approved 17-view accumulated-gradient SH0 finishing stage."""

    from gaussian_renderer import render
    from local_renderer import Renderer as TexturedMeshRenderer
    from optimization_full_gs_confidence_canonical_mvc import (
        apply_view_flame_pose,
        build_ga_scene_multiview_items,
        canonical_mvc_load_textured_obj,
        render_gaussian_alpha_map,
    )

    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    load_arguments = _load_arguments(arguments, output_dir)
    model_arguments = argparse.Namespace(
        checkpoint=arguments.checkpoint,
        source_path=arguments.source_path,
        output_dir=str(output_dir),
        vhap_param=arguments.vhap_param,
    )
    gaussians, scene = _load_gaussian_model(model_arguments)
    gaussians.select_mesh_by_timestep(int(arguments.ga_timestep))
    multiview_items, selected_timestep = build_ga_scene_multiview_items(
        scene, load_arguments
    )
    if len(multiview_items) != int(arguments.expected_view_count):
        raise Sh0FinishError(
            f"expected {arguments.expected_view_count} views, found "
            f"{len(multiview_items)}"
        )

    device = gaussians.get_xyz.device
    gaussian_count = int(gaussians.get_xyz.shape[0])
    route_dir = Path(arguments.route_dir)
    source_preservation = load_route(
        route_dir, "src_pres", gaussian_count, appended_default=0.0
    ).to(device)
    target_appearance = load_route(
        route_dir, "tgt_app", gaussian_count, appended_default=1.0
    ).to(device)
    editable_flat = optimization_color_route(
        target_appearance=target_appearance,
        source_preservation=source_preservation,
        source_preservation_threshold=arguments.src_pres_hard_threshold,
        gradient_modulation=not arguments.disable_gradient_modulation,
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
            camera_number = (
                int(arguments.front_id)
                if name.startswith("extra_front_")
                else _camera_id(name, view_index)
            )
            with _posed_view(gaussians, selected_timestep, pose):
                package = render(camera, gaussians, pipeline, background)
                base = package["render"].detach().float().clamp(0, 1)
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
                    "camera": camera_number,
                    "view": camera,
                    "pose": pose,
                    "base": base,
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
    history: list[float] = []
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
        history.append(mean_loss)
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

    total_base_error = 0.0
    total_finished_error = 0.0
    total_pixels = 0
    unresolved_pixels = 0
    recovered_pixels = 0
    camera_summaries: dict[str, Any] = {}
    with torch.no_grad():
        for record in records:
            with _posed_view(
                gaussians, selected_timestep, record["pose"]
            ):
                finished = render(
                    record["view"], gaussians, pipeline, background
                )["render"].detach().float().clamp(0, 1)
            base_error = (record["base"] - record["target"]).abs().mean(dim=0)
            finished_error = (
                finished - record["target"]
            ).abs().mean(dim=0)
            valid = record["valid"]
            count = int(valid.sum().item())
            base_sum = float(base_error[valid].sum().item())
            finished_sum = float(finished_error[valid].sum().item())
            unresolved = int(
                (
                    valid
                    & (base_error >= arguments.error_threshold)
                    & (finished_error >= arguments.error_threshold)
                ).sum().item()
            )
            recovered = int(
                (
                    valid
                    & (base_error >= arguments.error_threshold)
                    & (finished_error < arguments.error_threshold)
                ).sum().item()
            )
            total_base_error += base_sum
            total_finished_error += finished_sum
            total_pixels += count
            unresolved_pixels += unresolved
            recovered_pixels += recovered
            camera_summaries[f"cam_{int(record['camera']):02d}"] = {
                "valid_pixels": count,
                "base_mean_l1": base_sum / max(count, 1),
                "oracle_mean_l1": finished_sum / max(count, 1),
                "unresolved_pixels": unresolved,
                "recovered_pixels": recovered,
            }

    summary: dict[str, Any] = {
        "character": arguments.character,
        "checkpoint": str(arguments.checkpoint),
        "selected_timestep": int(selected_timestep),
        "num_gaussians": gaussian_count,
        "editable_color_gaussians": int(editable.sum().item()),
        "color_frozen_gaussians": int(
            gaussian_count - editable.sum().item()
        ),
        "hard_src_pres_gaussians": int(
            (
                source_preservation >= arguments.src_pres_hard_threshold
            ).sum().item()
        ),
        "epochs": int(arguments.epochs),
        "feature_lr": float(arguments.feature_lr),
        "feature_rest_lr_scale": 0.05,
        "editable_route": (
            "tgt_app" if not arguments.disable_gradient_modulation else "uniform"
        ),
        "sh0_only": True,
        "respect_src_pres": not arguments.disable_gradient_modulation,
        "coherent_src_pres_color_override": {
            "enabled": False,
            "selected": 0,
        },
        "protected_internal_semantics": {
            "enabled": False,
            "gaussians": 0,
            "labels": [],
        },
        "accumulate_views": True,
        "front_owner_residual": False,
        "owner_relaxation": 0.5,
        "owner_min_weight": 0.05,
        "owner_max_rgb_step": 0.08,
        "surface_rebind": {
            "enabled": False,
            "selected": 0,
            "changed_binding": 0,
        },
        "saved_checkpoint": str(checkpoint_path),
        "epoch_mean_l1": history,
        "valid_pixels": total_pixels,
        "base_mean_l1": total_base_error / max(total_pixels, 1),
        "oracle_mean_l1": total_finished_error / max(total_pixels, 1),
        "relative_l1_reduction": (
            1.0 - total_finished_error / max(total_base_error, 1.0e-8)
        ),
        "unresolved_pixels": unresolved_pixels,
        "recovered_pixels": recovered_pixels,
        "camera_summaries": camera_summaries,
        "invariants": {
            "xyz": "frozen",
            "scale": "frozen",
            "rotation": "frozen",
            "opacity": "frozen",
            "sh_rest": "frozen",
            "binding": "frozen",
            "topology": "unchanged",
            "checkpoint_written": True,
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in summary.items()
                if key != "camera_summaries"
            },
            indent=2,
        )
    )
    if os.environ.get("EMS4D_FAST_SKIP_DIAGNOSTIC_IO", "0") == "1":
        print("[FAST] SH0 diagnostic PNG/HTML is outside the production contract")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-path", required=True)
    parser.add_argument("--vhap-param", required=True)
    parser.add_argument("--front-image", required=True)
    parser.add_argument("--textured-mesh-obj", required=True)
    parser.add_argument("--route-dir", required=True)
    parser.add_argument("--output-dir", required=True)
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
    parser.add_argument("--expected-view-count", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--feature-lr", type=float, default=0.01)
    parser.add_argument("--mesh-fg-threshold", type=float, default=0.50)
    parser.add_argument("--current-alpha-threshold", type=float, default=0.80)
    parser.add_argument("--boundary-margin", type=int, default=4)
    parser.add_argument("--src-pres-hard-threshold", type=float, default=0.50)
    parser.add_argument("--save-checkpoint", required=True)
    parser.add_argument("--checkpoint-iteration", type=int, default=400)
    parser.add_argument("--run-label", default="Targeted tgt_app SH0 finish")
    parser.add_argument("--error-threshold", type=float, default=0.05)
    parser.add_argument("--disable-gradient-modulation", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    finish_sh0(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
