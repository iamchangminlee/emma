"""Native human-distribution prior regularization.

The numerical operation order intentionally matches the qualified historical
optimizer. This module performs no random draws.
"""

from __future__ import annotations

import math

import torch

from emma.external.gaussian_avatar import gaussian_avatar_module


SH_UTILS_SHA256 = (
    "7d1ff267546390635e6d1f68c4f88c4a8b052482d5c9be1d32f06bc69e9a96e7"
)
_sh_utils = gaussian_avatar_module(
    "utils.sh_utils", sha256=SH_UTILS_SHA256
)
SH2RGB = _sh_utils.SH2RGB



def gaussian_per_face_deviation(values, binding):
    if binding is None:
        return torch.zeros((int(values.shape[0]),), device=values.device, dtype=values.dtype)
    n = min(int(values.shape[0]), int(binding.shape[0]))
    if n <= 0:
        return torch.zeros((0,), device=values.device, dtype=values.dtype)
    v = values[:n]
    b = binding[:n].to(device=values.device).long()
    valid = b >= 0
    out = torch.zeros((n,), device=values.device, dtype=values.dtype)
    if not bool(valid.any()):
        return out
    max_face = int(b[valid].max().detach().item()) + 1
    if v.ndim == 1:
        sums = torch.zeros((max_face,), device=values.device, dtype=values.dtype)
        counts = torch.zeros((max_face,), device=values.device, dtype=values.dtype)
        sums.index_add_(0, b[valid], v[valid])
        counts.index_add_(0, b[valid], torch.ones_like(v[valid]))
        means = sums / counts.clamp_min(1.0)
        out = (v - means[b.clamp_min(0).clamp_max(max_face - 1)]).abs()
    else:
        sums = torch.zeros((max_face, v.shape[1]), device=values.device, dtype=values.dtype)
        counts = torch.zeros((max_face, 1), device=values.device, dtype=values.dtype)
        sums.index_add_(0, b[valid], v[valid])
        counts.index_add_(0, b[valid], torch.ones((int(valid.sum().item()), 1), device=values.device, dtype=values.dtype))
        means = sums / counts.clamp_min(1.0)
        # The raw sqrt has an undefined gradient at exactly zero distance.
        # Support splats on the same face often share identical texture colors,
        # so zero color deviation is common and would create NaN gradients.
        dist2 = (v - means[b.clamp_min(0).clamp_max(max_face - 1)]).pow(2).sum(dim=-1)
        eps = torch.as_tensor(1e-12, device=values.device, dtype=values.dtype)
        out = (dist2 + eps).sqrt() - eps.sqrt()
    return out


def gaussian_per_face_residual(values, binding):
    if binding is None:
        return torch.zeros_like(values)
    n = min(int(values.shape[0]), int(binding.shape[0]))
    out = torch.zeros_like(values[:n])
    if n <= 0:
        return out
    v = values[:n]
    b = binding[:n].to(device=values.device).long()
    valid = b >= 0
    if not bool(valid.any()):
        return out
    max_face = int(b[valid].max().detach().item()) + 1
    sums = torch.zeros((max_face, v.shape[1]), device=values.device, dtype=values.dtype)
    counts = torch.zeros((max_face, 1), device=values.device, dtype=values.dtype)
    sums.index_add_(0, b[valid], v[valid])
    counts.index_add_(
        0, b[valid],
        torch.ones((int(valid.sum().item()), 1), device=values.device, dtype=values.dtype),
    )
    means = sums / counts.clamp_min(1.0)
    out[valid] = v[valid] - means[b[valid]]
    return out


def human_distribution_prior_regularization(gaussians, maps, args):
    if not getattr(args, "use_human_distribution_prior", False):
        return None, None
    if maps is None or not hasattr(gaussians, "_features_dc"):
        return None, None
    required = ["weight", "color_dev", "opacity", "log_scale", "bright_low_op", "gray_low_op"]
    if any(maps.get(k) is None for k in required):
        return None, None

    fdc = gaussians._features_dc
    cur_sh = fdc[:, 0, :] if fdc.ndim == 3 else fdc
    rgb = torch.nan_to_num(SH2RGB(cur_sh), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    dtype = rgb.dtype
    device = rgb.device
    opacity = torch.nan_to_num(torch.sigmoid(gaussians._opacity.to(device=device, dtype=dtype)).view(-1), nan=0.0, posinf=1.0, neginf=0.0)
    log_scale_axes = torch.nan_to_num(gaussians._scaling.to(device=device, dtype=dtype), nan=-12.0, posinf=2.0, neginf=-20.0)
    log_scale = log_scale_axes.mean(dim=1)
    scale = torch.exp(log_scale.clamp(-20.0, 2.0))

    n = min(
        int(rgb.shape[0]),
        int(opacity.shape[0]),
        int(log_scale.shape[0]),
        int(maps["weight"].shape[0]),
        int(maps["color_dev"].shape[0]),
        int(maps["opacity"].shape[0]),
        int(maps["log_scale"].shape[0]),
        int(maps["bright_low_op"].shape[0]),
        int(maps["gray_low_op"].shape[0]),
        int(gaussians.binding.shape[0]) if gaussians.binding is not None else int(rgb.shape[0]),
    )
    axis_cap_w = float(getattr(args, "human_distribution_scale_axis_cap_weight", 0.0))
    if axis_cap_w > 0.0:
        if maps.get("log_scale_axes") is None:
            return None, None
        n = min(n, int(maps["log_scale_axes"].shape[0]))
    xyz_residual_w = float(getattr(args, "human_distribution_xyz_residual_weight", 0.0))
    if xyz_residual_w > 0.0:
        if maps.get("xyz_face_residual") is None:
            return None, None
        n = min(n, int(maps["xyz_face_residual"].shape[0]))
    if n <= 0:
        return None, None

    support_start = int(getattr(gaussians, "_surface_support_start_index", -1))
    source_n = n
    if support_start > 0:
        source_n = min(n, support_start)

    def _clean_map(name, nan=0.0, pos=1.0, neg=0.0, clamp=None):
        x = torch.nan_to_num(maps[name][:n].to(device=device, dtype=dtype), nan=nan, posinf=pos, neginf=neg)
        if clamp is not None:
            x = x.clamp(float(clamp[0]), float(clamp[1]))
        return x.detach()

    def _same_face_source_mean(src_values, default=0.0):
        out = src_values.clone()
        if gaussians.binding is None or source_n <= 0 or n <= source_n:
            return out, torch.zeros((n,), device=device, dtype=dtype)
        b = gaussians.binding[:n].to(device=device).long()
        src_b = b[:source_n]
        valid = src_b >= 0
        support_mask = torch.zeros((n,), device=device, dtype=torch.bool)
        support_mask[source_n:n] = True
        valid_support = support_mask & (b >= 0)
        support_valid = torch.zeros((n,), device=device, dtype=dtype)
        if not bool(valid.any()) or not bool(valid_support.any()):
            return out, support_valid
        max_face = int(torch.maximum(src_b[valid].max(), b[valid_support].max()).detach().item()) + 1
        sums = torch.zeros((max_face,), device=device, dtype=dtype)
        counts = torch.zeros((max_face,), device=device, dtype=dtype)
        sums.index_add_(0, src_b[valid], src_values[:source_n][valid])
        counts.index_add_(0, src_b[valid], torch.ones_like(src_values[:source_n][valid]))
        means = sums / counts.clamp_min(1.0)
        q = b[source_n:n].clamp_min(0).clamp_max(max_face - 1)
        has = counts[q] > 0
        if bool(has.any()):
            idx = torch.arange(source_n, n, device=device)[has]
            out[idx] = means[q[has]]
            support_valid[idx] = 1.0
        return out, support_valid

    rgb = rgb[:n]
    opacity = opacity[:n]
    log_scale_axes = log_scale_axes[:n]
    log_scale = log_scale[:n]
    w = _clean_map("weight", nan=0.0, pos=0.0, neg=0.0, clamp=(0.0, 1.0))
    src_color_dev = _clean_map("color_dev", nan=0.0, pos=0.0, neg=0.0)
    src_opacity = _clean_map("opacity", nan=0.0, pos=1.0, neg=0.0, clamp=(0.0, 1.0))
    src_log_scale = _clean_map("log_scale", nan=-12.0, pos=2.0, neg=-20.0)
    src_log_scale_axes = None
    if maps.get("log_scale_axes") is not None:
        src_log_scale_axes = torch.nan_to_num(
            maps["log_scale_axes"][:n].to(device=device, dtype=dtype),
            nan=-12.0, posinf=2.0, neginf=-20.0,
        ).detach()
    src_xyz_face_residual = None
    if maps.get("xyz_face_residual") is not None:
        src_xyz_face_residual = torch.nan_to_num(
            maps["xyz_face_residual"][:n].to(device=device, dtype=dtype),
            nan=0.0, posinf=0.0, neginf=0.0,
        ).detach()
    src_bright = _clean_map("bright_low_op", nan=0.0, pos=1.0, neg=0.0, clamp=(0.0, 1.0))
    src_gray = _clean_map("gray_low_op", nan=0.0, pos=1.0, neg=0.0, clamp=(0.0, 1.0))
    geo_edit = _clean_map("geo_edit", nan=0.0, pos=1.0, neg=0.0, clamp=(0.0, 1.0)) if maps.get("geo_edit") is not None else torch.zeros_like(w)
    app_edit = _clean_map("app_edit", nan=0.0, pos=1.0, neg=0.0, clamp=(0.0, 1.0)) if maps.get("app_edit") is not None else torch.zeros_like(w)
    opacity_edit = _clean_map("opacity_edit", nan=0.0, pos=1.0, neg=0.0, clamp=(0.0, 1.0)) if maps.get("opacity_edit") is not None else torch.zeros_like(w)

    support_valid = torch.zeros((n,), device=device, dtype=dtype)
    if source_n < n:
        support_w = float(getattr(args, "human_distribution_support_neighbor_weight", 0.0))
        src_color_dev, support_valid = _same_face_source_mean(src_color_dev, default=0.0)
        src_opacity, _ = _same_face_source_mean(src_opacity, default=0.0)
        src_log_scale, _ = _same_face_source_mean(src_log_scale, default=-12.0)
        src_bright, _ = _same_face_source_mean(src_bright, default=0.0)
        src_gray, _ = _same_face_source_mean(src_gray, default=0.0)
        support_mask = torch.zeros((n,), device=device, dtype=torch.bool)
        support_mask[source_n:n] = True
        w = torch.where(support_mask, support_valid * support_w, w)

    if float(getattr(args, "human_distribution_prior_weight_floor", 0.0)) > 0:
        floor = float(args.human_distribution_prior_weight_floor)
        w = torch.where(w > 0, w.clamp_min(floor), w)
    w = w.detach()
    if not bool((w > 1e-8).any()):
        return None, {"loss": 0.0, "active": 0.0, "support_active": 0.0}

    def _suppress_by_edit(base, name):
        if name == "opacity_weight":
            strength = float(getattr(args, "human_distribution_opacity_edit_suppress", 0.0))
            edit = opacity_edit
        elif name == "scale_weight":
            strength = float(getattr(args, "human_distribution_scale_geo_suppress", 0.0))
            edit = torch.maximum(geo_edit, opacity_edit)
        elif name == "risk_weight":
            strength = float(getattr(args, "human_distribution_risk_edit_suppress", 0.0))
            edit = torch.maximum(opacity_edit, app_edit)
        else:
            strength = 0.0
            edit = None
        if strength <= 0.0 or edit is None:
            return base
        release = (1.0 - strength * edit).clamp(0.0, 1.0)
        return (base * release).clamp(0.0, 1.0)

    def _typed_weight(name):
        tw = maps.get(name) if maps is not None else None
        if tw is None:
            return _suppress_by_edit(w, name)
        tw = torch.nan_to_num(tw[:n].to(device=device, dtype=dtype), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0).detach()
        # Optional per-type maps refine the base active mask. If the file is absent,
        # load_static_gaussian_scalar_map returns zeros, so fall back to base weights.
        if not bool((tw > 1e-8).any()):
            return _suppress_by_edit(w, name)
        return _suppress_by_edit((w * tw).clamp(0.0, 1.0), name)

    losses = []
    stats = {
        "active": float((w > 1e-8).float().mean().detach().item()),
        "support_active": float((support_valid > 0).float().mean().detach().item()) if source_n < n else 0.0,
        "geo_edit_mean": float(geo_edit.mean().detach().item()),
        "app_edit_mean": float(app_edit.mean().detach().item()),
        "opacity_edit_mean": float(opacity_edit.mean().detach().item()),
    }
    denom = w.sum().clamp_min(1e-6)

    def _weighted_mean(x, ww=w):
        return (ww * x).sum() / ww.sum().clamp_min(1e-6)

    def _weighted_std(x, mean=None, ww=w):
        if mean is None:
            mean = _weighted_mean(x, ww)
        var = (ww * (x - mean).pow(2)).sum() / ww.sum().clamp_min(1e-6)
        eps = torch.as_tensor(1e-12, device=device, dtype=dtype)
        return torch.sqrt(var + eps)

    def _moment_match_loss(cur, ref, ww=w):
        cur_mean = _weighted_mean(cur, ww)
        ref_mean = _weighted_mean(ref, ww).detach()
        cur_std = _weighted_std(cur, cur_mean, ww)
        ref_std = _weighted_std(ref, ref_mean, ww).detach()
        std_mult = float(getattr(args, "human_distribution_moment_std_mult", 1.0))
        raw = (cur_mean - ref_mean).pow(2) + std_mult * (cur_std - ref_std).pow(2)
        return raw, cur_mean, ref_mean, cur_std, ref_std

    cur_color_dev = None
    color_w = float(getattr(args, "human_distribution_color_dev_weight", 0.0))
    if color_w > 0.0:
        cur_color_dev = gaussian_per_face_deviation(rgb, gaussians.binding)[:n]
        cur_color_dev = torch.nan_to_num(cur_color_dev, nan=0.0, posinf=1.0, neginf=0.0)
        cap = src_color_dev * float(args.human_distribution_color_dev_ratio) + float(args.human_distribution_color_dev_margin)
        excess = (cur_color_dev - cap).clamp_min(0.0)
        wc = _typed_weight("color_weight")
        raw = (wc * excess.pow(2)).sum() / wc.sum().clamp_min(1e-6)
        losses.append(color_w * raw)
        stats["color_dev"] = float(raw.detach().item())
        stats["color_dev_mean"] = float(cur_color_dev.mean().detach().item())

    residual_moment_w = float(getattr(args, "human_distribution_residual_moment_weight", 0.0))
    if residual_moment_w > 0.0:
        if cur_color_dev is None:
            cur_color_dev = gaussian_per_face_deviation(rgb, gaussians.binding)[:n]
            cur_color_dev = torch.nan_to_num(cur_color_dev, nan=0.0, posinf=1.0, neginf=0.0)
        raw, cur_mean, ref_mean, cur_std, ref_std = _moment_match_loss(cur_color_dev, src_color_dev, _typed_weight("color_weight"))
        losses.append(residual_moment_w * raw)
        stats["residual_moment"] = float(raw.detach().item())
        stats["residual_cur_mean"] = float(cur_mean.detach().item())
        stats["residual_ref_mean"] = float(ref_mean.detach().item())
        stats["residual_cur_std"] = float(cur_std.detach().item())
        stats["residual_ref_std"] = float(ref_std.detach().item())

    if xyz_residual_w > 0.0 and src_xyz_face_residual is not None:
        cur_xyz_residual = gaussian_per_face_residual(gaussians._xyz[:n], gaussians.binding[:n])
        delta2 = (cur_xyz_residual - src_xyz_face_residual).pow(2).sum(dim=-1)
        eps = torch.as_tensor(1e-12, device=device, dtype=dtype)
        delta = (delta2 + eps).sqrt() - eps.sqrt()
        excess = (delta - float(args.human_distribution_xyz_residual_margin)).clamp_min(0.0)
        raw = (w * excess.pow(2)).sum() / w.sum().clamp_min(1e-6)
        losses.append(xyz_residual_w * raw)
        stats["xyz_residual"] = float(raw.detach().item())
        stats["xyz_residual_mean"] = float(delta.mean().detach().item())

    op_w = float(getattr(args, "human_distribution_opacity_floor_weight", 0.0))
    if op_w > 0.0:
        floor = (src_opacity * float(args.human_distribution_opacity_floor_ratio) - float(args.human_distribution_opacity_floor_margin)).clamp(0.0, 1.0)
        high = (src_opacity >= float(args.human_distribution_opacity_source_threshold)).to(dtype)
        gap = (floor - opacity).clamp_min(0.0)
        wo = _typed_weight("opacity_weight")
        raw = (wo * high * gap.pow(2)).sum() / (wo * high).sum().clamp_min(1e-6)
        losses.append(op_w * raw)
        stats["opacity_floor"] = float(raw.detach().item())
        stats["opacity_mean"] = float(opacity.mean().detach().item())

    opacity_moment_w = float(getattr(args, "human_distribution_opacity_moment_weight", 0.0))
    if opacity_moment_w > 0.0:
        wo_moment = _typed_weight("opacity_weight")
        moment_suppress = float(getattr(args, "human_distribution_moment_edit_suppress", 0.0))
        if moment_suppress > 0.0:
            wo_moment = (wo_moment * (1.0 - moment_suppress * opacity_edit).clamp(0.0, 1.0)).clamp(0.0, 1.0)
        raw, cur_mean, ref_mean, cur_std, ref_std = _moment_match_loss(opacity, src_opacity, wo_moment)
        losses.append(opacity_moment_w * raw)
        stats["opacity_moment"] = float(raw.detach().item())
        stats["opacity_cur_mean"] = float(cur_mean.detach().item())
        stats["opacity_ref_mean"] = float(ref_mean.detach().item())
        stats["opacity_cur_std"] = float(cur_std.detach().item())
        stats["opacity_ref_std"] = float(ref_std.detach().item())

    scale_w = float(getattr(args, "human_distribution_scale_cap_weight", 0.0))
    if scale_w > 0.0:
        cap = src_log_scale + math.log(max(float(args.human_distribution_scale_cap_ratio), 1e-6)) + float(args.human_distribution_scale_cap_margin)
        excess = (log_scale - cap).clamp_min(0.0)
        ws = _typed_weight("scale_weight")
        raw = (ws * excess.pow(2)).sum() / ws.sum().clamp_min(1e-6)
        losses.append(scale_w * raw)
        stats["scale_cap"] = float(raw.detach().item())
        stats["scale_mean"] = float(scale[:n].mean().detach().item())

    if axis_cap_w > 0.0 and src_log_scale_axes is not None:
        axis_margin = (
            math.log(max(float(args.human_distribution_scale_axis_cap_ratio), 1e-6))
            + float(args.human_distribution_scale_axis_cap_margin)
        )
        axis_excess = (log_scale_axes - src_log_scale_axes - axis_margin).clamp_min(0.0)
        ws_axis = _typed_weight("scale_weight")
        raw = (ws_axis[:, None] * axis_excess.pow(2)).sum() / (3.0 * ws_axis.sum().clamp_min(1e-6))
        losses.append(axis_cap_w * raw)
        stats["scale_axis_cap"] = float(raw.detach().item())
        stats["scale_axis_excess_active"] = float((axis_excess > 0).float().mean().detach().item())

    scale_moment_w = float(getattr(args, "human_distribution_scale_moment_weight", 0.0))
    if scale_moment_w > 0.0:
        ws_moment = _typed_weight("scale_weight")
        moment_suppress = float(getattr(args, "human_distribution_moment_edit_suppress", 0.0))
        if moment_suppress > 0.0:
            edit = torch.maximum(geo_edit, opacity_edit)
            ws_moment = (ws_moment * (1.0 - moment_suppress * edit).clamp(0.0, 1.0)).clamp(0.0, 1.0)
        raw, cur_mean, ref_mean, cur_std, ref_std = _moment_match_loss(log_scale, src_log_scale, ws_moment)
        losses.append(scale_moment_w * raw)
        stats["scale_moment"] = float(raw.detach().item())
        stats["scale_cur_mean"] = float(cur_mean.detach().item())
        stats["scale_ref_mean"] = float(ref_mean.detach().item())
        stats["scale_cur_std"] = float(cur_std.detach().item())
        stats["scale_ref_std"] = float(ref_std.detach().item())

    luma = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]).clamp(0.0, 1.0)
    saturation = (rgb.max(dim=1).values - rgb.min(dim=1).values).clamp(0.0, 1.0)
    bright_risk = (luma * (1.0 - opacity)).clamp(0.0, 1.0)
    gray_risk = ((1.0 - saturation) * luma * (1.0 - opacity)).clamp(0.0, 1.0)

    bright_w = float(getattr(args, "human_distribution_bright_low_op_weight", 0.0))
    if bright_w > 0.0:
        cap = src_bright * float(args.human_distribution_risk_ratio) + float(args.human_distribution_risk_margin)
        excess = (bright_risk - cap).clamp_min(0.0)
        wr = _typed_weight("risk_weight")
        raw = (wr * excess.pow(2)).sum() / wr.sum().clamp_min(1e-6)
        losses.append(bright_w * raw)
        stats["bright_low_op"] = float(raw.detach().item())

    gray_w = float(getattr(args, "human_distribution_gray_low_op_weight", 0.0))
    if gray_w > 0.0:
        cap = src_gray * float(args.human_distribution_risk_ratio) + float(args.human_distribution_risk_margin)
        excess = (gray_risk - cap).clamp_min(0.0)
        wr = _typed_weight("risk_weight")
        raw = (wr * excess.pow(2)).sum() / wr.sum().clamp_min(1e-6)
        losses.append(gray_w * raw)
        stats["gray_low_op"] = float(raw.detach().item())
        stats["gray_low_op_mean"] = float(gray_risk.mean().detach().item())

    risk_moment_w = float(getattr(args, "human_distribution_risk_moment_weight", 0.0))
    if risk_moment_w > 0.0:
        wr = _typed_weight("risk_weight")
        bright_raw, _, _, _, _ = _moment_match_loss(bright_risk, src_bright, wr)
        gray_raw, _, _, _, _ = _moment_match_loss(gray_risk, src_gray, wr)
        raw = 0.5 * (bright_raw + gray_raw)
        losses.append(risk_moment_w * raw)
        stats["risk_moment"] = float(raw.detach().item())

    if not losses:
        return None, None
    total = sum(losses)
    if not torch.isfinite(total):
        stats["loss"] = 0.0
        stats["skipped_nonfinite"] = 1.0
        return None, stats
    stats["loss"] = float(total.detach().item())
    return total, stats

