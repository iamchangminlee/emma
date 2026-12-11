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


def source_anchor_regularization(
    gaussians,
    refs,
    args,
    preserve_mask=None,
    geo_edit_signal=None,
    app_edit_signal=None,
    opacity_edit_signal=None,
):
    if not getattr(args, "use_source_anchor", False) or refs is None:
        return None
    if "xyz" not in refs or not hasattr(gaussians, "_xyz"):
        return None

    device = gaussians._xyz.device
    dtype = gaussians._xyz.dtype
    n = min(int(gaussians._xyz.shape[0]), int(refs["xyz"].shape[0]))
    if n <= 0:
        return None

    base_preserve_w, edit = source_anchor_edit_weights(
        None, n, args, device, dtype
    )

    def weights_from_signal(signal):
        if signal is None:
            return base_preserve_w, edit
        return source_anchor_edit_weights(signal, n, args, device, dtype)

    geo_preserve_w, _ = weights_from_signal(geo_edit_signal)
    app_preserve_w, _ = weights_from_signal(app_edit_signal)
    opacity_preserve_w, opacity_edit = weights_from_signal(opacity_edit_signal)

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

    boundary_release = getattr(gaussians, "_outside_geo_anchor_release_mask", None)
    if boundary_release is not None:
        release = torch.zeros((n,), device=device, dtype=dtype)
        m = min(n, int(boundary_release.shape[0]))
        release[:m] = boundary_release[:m].to(
            device=device, dtype=dtype
        ).clamp(0.0, 1.0)
        keep = 1.0 - release.detach()
        geo_preserve_w = geo_preserve_w * keep
        opacity_preserve_w = opacity_preserve_w * keep

    losses = []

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
        opacity_erosion_raw = (opacity_w * loss).mean()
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

    return sum(losses) if losses else None
