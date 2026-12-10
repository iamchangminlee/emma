"""Native source-preservation anchor objective.

The operation order intentionally matches the qualified historical optimizer.
This module performs no imports or random draws beyond importing ``torch``.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def capture_source_anchor_reference(gaussians):
    refs = {}
    for name, attr in (
        ("xyz", "_xyz"),
        ("scaling", "_scaling"),
        ("opacity", "_opacity"),
        ("rotation", "_rotation"),
        ("features_dc", "_features_dc"),
        ("features_rest", "_features_rest"),
    ):
        value = getattr(gaussians, attr, None)
        if value is not None and torch.is_tensor(value):
            refs[name] = value.detach().clone()
    return refs


@torch.no_grad()
def trim_source_anchor_reference(refs, keep_mask):
    if refs is None or keep_mask is None:
        return refs
    out = {}
    for key, value in refs.items():
        if value is None or not torch.is_tensor(value):
            out[key] = value
            continue
        m = min(value.shape[0], keep_mask.shape[0])
        out[key] = value[:m][keep_mask[:m].to(device=value.device)].detach().clone()
    return out


def source_anchor_edit_weights(gs_deform, n, args, device, dtype):
    if gs_deform is None:
        edit = torch.zeros((n,), device=device, dtype=dtype)
    else:
        m = min(n, gs_deform.shape[0])
        edit = torch.zeros((n,), device=device, dtype=dtype)
        edit[:m] = gs_deform[:m].to(device=device, dtype=dtype).clamp(0.0, 1.0)

    floor = float(args.source_anchor_edit_floor)
    ceil = float(args.source_anchor_edit_ceil)
    if ceil > floor:
        edit = ((edit - floor) / max(ceil - floor, 1e-8)).clamp(0.0, 1.0)
    else:
        edit = (edit >= floor).to(dtype)
    if float(args.source_anchor_edit_power) != 1.0:
        edit = edit ** float(args.source_anchor_edit_power)

    min_preserve = float(args.source_anchor_min_preserve)
    preserve = min_preserve + (1.0 - min_preserve) * (1.0 - edit)
    return preserve.detach(), edit.detach()


def select_source_anchor_edit_signal(gs_deform, gs_edit_map, args, device):
    mode = getattr(args, "source_anchor_edit_signal", "deform")
    if mode == "edit_map":
        return gs_edit_map
    if mode == "max":
        if gs_deform is None:
            return gs_edit_map
        if gs_edit_map is None:
            return gs_deform
        n = max(int(gs_deform.shape[0]), int(gs_edit_map.shape[0]))
        out = torch.zeros((n,), device=device, dtype=torch.float32)
        out[: gs_deform.shape[0]] = gs_deform.to(
            device=device, dtype=torch.float32
        ).clamp(0.0, 1.0)
        m = int(gs_edit_map.shape[0])
        out[:m] = torch.maximum(
            out[:m],
            gs_edit_map.to(device=device, dtype=torch.float32).clamp(0.0, 1.0),
        )
        return out
    return gs_deform


def source_anchor_regularization(
    gaussians,
    refs,
    gs_deform,
    args,
    persistent_score=None,
    persistent_obs=None,
    preserve_mask=None,
    geo_edit_signal=None,
    app_edit_signal=None,
    opacity_edit_signal=None,
):
    if not getattr(args, "use_source_anchor", False) or refs is None:
        return None, None
    if "xyz" not in refs or not hasattr(gaussians, "_xyz"):
        return None, None

    device = gaussians._xyz.device
    dtype = gaussians._xyz.dtype
    n = min(int(gaussians._xyz.shape[0]), int(refs["xyz"].shape[0]))
    if n <= 0:
        return None, None

    base_preserve_w, edit = source_anchor_edit_weights(
        gs_deform, n, args, device, dtype
    )

    def weights_from_signal(signal):
        if signal is None:
            return base_preserve_w, edit
        return source_anchor_edit_weights(signal, n, args, device, dtype)

    geo_preserve_w, geo_edit = weights_from_signal(geo_edit_signal)
    app_preserve_w, app_edit = weights_from_signal(app_edit_signal)
    opacity_preserve_w, opacity_edit = weights_from_signal(opacity_edit_signal)

    preserve_gate_mean = None
    preserve_gate = None
    if preserve_mask is not None:
        m = min(n, int(preserve_mask.shape[0]))
        preserve_gate = torch.zeros((n,), device=device, dtype=dtype)
        preserve_gate[:m] = preserve_mask[:m].to(
            device=device, dtype=dtype
        ).clamp(0.0, 1.0)
        floor = float(getattr(args, "source_anchor_preserve_mask_floor", 0.0))
        if floor > 0.0:
            preserve_gate = torch.where(
                preserve_gate >= floor,
                preserve_gate,
                torch.zeros_like(preserve_gate),
            )
            if floor < 1.0:
                preserve_gate = ((preserve_gate - floor) / max(1.0 - floor, 1e-8)).clamp(0.0, 1.0)
        power = float(getattr(args, "source_anchor_preserve_mask_power", 1.0))
        if power != 1.0:
            preserve_gate = torch.where(
                preserve_gate > 0,
                preserve_gate.clamp_min(1e-8).pow(power),
                preserve_gate,
            )
        preserve_gate = preserve_gate.detach()
        preserve_gate_mean = float(preserve_gate.mean().detach().item())

    def apply_preserve_gate(preserve_w, min_preserve=None):
        if preserve_gate is None:
            return preserve_w
        if min_preserve is None:
            min_preserve = float(args.source_anchor_min_preserve)
        return min_preserve + preserve_gate * (preserve_w - min_preserve)

    geo_min_preserve = float(getattr(args, "source_anchor_geo_min_preserve", -1.0))
    if geo_min_preserve < 0.0:
        geo_min_preserve = float(args.source_anchor_min_preserve)
    geo_preserve_w = apply_preserve_gate(geo_preserve_w, geo_min_preserve)
    app_preserve_w = apply_preserve_gate(app_preserve_w)
    opacity_preserve_w = apply_preserve_gate(opacity_preserve_w)
    base_preserve_w = apply_preserve_gate(base_preserve_w)

    boundary_release_frac = 0.0
    boundary_release = getattr(gaussians, "_outside_geo_anchor_release_mask", None)
    if boundary_release is not None:
        release = torch.zeros((n,), device=device, dtype=dtype)
        m = min(n, int(boundary_release.shape[0]))
        release[:m] = boundary_release[:m].to(
            device=device, dtype=dtype
        ).clamp(0.0, 1.0)
        boundary_release_frac = float(
            (release > 0.5).float().mean().detach().item()
        )
        keep = 1.0 - release.detach()
        geo_preserve_w = geo_preserve_w * keep
        opacity_preserve_w = opacity_preserve_w * keep

    losses = []
    opacity_erosion_raw = None
    opacity_erosion_active = None

    if float(args.source_anchor_lambda_xyz) > 0 and "xyz" in refs:
        delta = gaussians._xyz[:n] - refs["xyz"][:n].to(
            device=device, dtype=dtype
        )
        thresh = max(float(args.source_anchor_xyz_threshold), 1e-8)
        loss = delta.pow(2).sum(dim=-1) / (thresh * thresh)
        losses.append(
            float(args.source_anchor_lambda_xyz) * (geo_preserve_w * loss).mean()
        )

    if (
        float(args.source_anchor_lambda_scale) > 0
        and "scaling" in refs
        and hasattr(gaussians, "_scaling")
    ):
        m = min(
            n,
            int(gaussians._scaling.shape[0]),
            int(refs["scaling"].shape[0]),
        )
        delta = gaussians._scaling[:m] - refs["scaling"][:m].to(
            device=device, dtype=gaussians._scaling.dtype
        )
        thresh = max(float(args.source_anchor_scale_threshold), 1e-8)
        loss = (delta.pow(2).sum(dim=-1) / (thresh * thresh)).to(dtype)
        losses.append(
            float(args.source_anchor_lambda_scale)
            * (geo_preserve_w[:m] * loss).mean()
        )

    if (
        float(args.source_anchor_lambda_opacity) > 0
        and "opacity" in refs
        and hasattr(gaussians, "_opacity")
    ):
        m = min(
            n,
            int(gaussians._opacity.shape[0]),
            int(refs["opacity"].shape[0]),
        )
        op = torch.sigmoid(
            gaussians._opacity[:m].to(device=device, dtype=dtype)
        ).view(-1)
        ref_op = torch.sigmoid(
            refs["opacity"][:m].to(device=device, dtype=dtype)
        ).view(-1)
        thresh = max(float(args.source_anchor_opacity_threshold), 1e-8)
        loss = (op - ref_op).pow(2) / (thresh * thresh)
        opacity_w = opacity_preserve_w[:m]
        max_score = float(
            getattr(args, "source_anchor_opacity_persistent_max_score", -1.0)
        )
        if (
            max_score >= 0.0
            and persistent_score is not None
            and persistent_obs is not None
        ):
            k = min(
                m, int(persistent_score.shape[0]), int(persistent_obs.shape[0])
            )
            if k > 0:
                keep_w = torch.ones((m,), device=device, dtype=dtype)
                score_k = persistent_score[:k].to(
                    device=device, dtype=torch.float32
                )
                obs_k = persistent_obs[:k].to(
                    device=device, dtype=torch.float32
                )
                unsafe = (score_k >= max_score) & (
                    obs_k >= float(args.source_anchor_opacity_persistent_min_obs)
                )
                keep_k = keep_w[:k]
                keep_k[unsafe] = float(
                    args.source_anchor_opacity_persistent_downweight
                )
                keep_w[:k] = keep_k
                opacity_w = opacity_w * keep_w.detach()
        losses.append(
            float(args.source_anchor_lambda_opacity) * (opacity_w * loss).mean()
        )

    if (
        float(getattr(args, "source_anchor_opacity_erosion_weight", 0.0)) > 0
        and "opacity" in refs
        and hasattr(gaussians, "_opacity")
    ):
        m = min(
            n,
            int(gaussians._opacity.shape[0]),
            int(refs["opacity"].shape[0]),
        )
        op = torch.sigmoid(
            gaussians._opacity[:m].to(device=device, dtype=dtype)
        ).view(-1)
        ref_op = torch.sigmoid(
            refs["opacity"][:m].to(device=device, dtype=dtype)
        ).view(-1)
        ratio = float(getattr(args, "source_anchor_opacity_erosion_ratio", 0.90))
        margin = float(getattr(args, "source_anchor_opacity_erosion_margin", 0.0))
        floor_op = (ref_op * ratio - margin).clamp(0.0, 1.0)
        gap = (floor_op - op).clamp_min(0.0)
        thresh = max(
            float(getattr(args, "source_anchor_opacity_erosion_threshold", 0.03)),
            1e-8,
        )
        loss = (gap / thresh).pow(2)

        preserve_floor = float(
            getattr(args, "source_anchor_opacity_erosion_preserve_floor", 0.0)
        )
        opacity_w = opacity_preserve_w[:m].clamp_min(preserve_floor)
        max_score = float(
            getattr(args, "source_anchor_opacity_persistent_max_score", -1.0)
        )
        if (
            max_score >= 0.0
            and persistent_score is not None
            and persistent_obs is not None
        ):
            k = min(
                m, int(persistent_score.shape[0]), int(persistent_obs.shape[0])
            )
            if k > 0:
                keep_w = torch.ones((m,), device=device, dtype=dtype)
                score_k = persistent_score[:k].to(
                    device=device, dtype=torch.float32
                )
                obs_k = persistent_obs[:k].to(
                    device=device, dtype=torch.float32
                )
                unsafe = (score_k >= max_score) & (
                    obs_k >= float(args.source_anchor_opacity_persistent_min_obs)
                )
                keep_k = keep_w[:k]
                keep_k[unsafe] = float(
                    args.source_anchor_opacity_persistent_downweight
                )
                keep_w[:k] = keep_k
                opacity_w = opacity_w * keep_w.detach()

        opacity_erosion_raw = (opacity_w * loss).mean()
        opacity_erosion_active = (gap > 0).to(dtype).mean()
        losses.append(
            float(args.source_anchor_opacity_erosion_weight)
            * opacity_erosion_raw
        )

    if (
        float(args.source_anchor_lambda_rotation) > 0
        and "rotation" in refs
        and hasattr(gaussians, "_rotation")
    ):
        m = min(
            n,
            int(gaussians._rotation.shape[0]),
            int(refs["rotation"].shape[0]),
        )
        delta = gaussians._rotation[:m] - refs["rotation"][:m].to(
            device=device, dtype=gaussians._rotation.dtype
        )
        thresh = max(float(args.source_anchor_rotation_threshold), 1e-8)
        loss = (delta.pow(2).sum(dim=-1) / (thresh * thresh)).to(dtype)
        losses.append(
            float(args.source_anchor_lambda_rotation)
            * (geo_preserve_w[:m] * loss).mean()
        )

    if (
        float(args.source_anchor_lambda_features) > 0
        and "features_dc" in refs
        and hasattr(gaussians, "_features_dc")
    ):
        m = min(
            n,
            int(gaussians._features_dc.shape[0]),
            int(refs["features_dc"].shape[0]),
        )
        delta = gaussians._features_dc[:m] - refs["features_dc"][:m].to(
            device=device, dtype=gaussians._features_dc.dtype
        )
        loss = delta.pow(2).flatten(1).mean(dim=-1).to(dtype)
        losses.append(
            float(args.source_anchor_lambda_features)
            * (app_preserve_w[:m] * loss).mean()
        )

    if not losses:
        return None, None

    total = sum(losses)
    stats = {
        "loss": float(total.detach().item()),
        "preserve_mean": float(base_preserve_w.mean().detach().item()),
        "edit_mean": float(edit.mean().detach().item()),
        "edit_high": float((edit > 0.5).float().mean().detach().item()),
        "geo_preserve_mean": float(geo_preserve_w.mean().detach().item()),
        "app_preserve_mean": float(app_preserve_w.mean().detach().item()),
        "opacity_preserve_mean": float(opacity_preserve_w.mean().detach().item()),
        "geo_edit_mean": float(geo_edit.mean().detach().item()),
        "app_edit_mean": float(app_edit.mean().detach().item()),
        "opacity_edit_mean": float(opacity_edit.mean().detach().item()),
        "boundary_release": boundary_release_frac,
    }
    if preserve_gate_mean is not None:
        stats["preserve_gate"] = preserve_gate_mean
    if opacity_erosion_raw is not None:
        stats["opacity_erosion"] = float(opacity_erosion_raw.detach().item())
        stats["opacity_erosion_active"] = float(
            opacity_erosion_active.detach().item()
        )
    return total, stats


__all__ = [
    "capture_source_anchor_reference",
    "select_source_anchor_edit_signal",
    "source_anchor_edit_weights",
    "source_anchor_regularization",
    "trim_source_anchor_reference",
]
