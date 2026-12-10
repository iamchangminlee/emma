"""Canonical multi-view losses, accumulated in the order used by the paper."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from emma.algorithms.morphing.objectives.multiview.masks import (
    canonical_mvc_alpha_edge_map,
    canonical_mvc_lowpass,
    canonical_mvc_masked_mean,
    canonical_mvc_mesh_outside_weight,
    canonical_mvc_sample_gaussian_scalar_from_render_ids,
    canonical_mvc_target_tensor,
)
from emma.algorithms.morphing.objectives.multiview.mesh import (
    render_precomputed_color_tensor,
)
from emma.algorithms.morphing.objectives.photometric import (
    ssim,
    weighted_image_gradient_loss,
    weighted_l1_loss,
    weighted_spurious_gradient_loss,
)


def _source_losses(
    source_alpha_floor_weight, target, args, out, alpha_t, stats, defer_monitor_stats,
    alpha_cur, losses, source_rgb_weight, source_rgb_alpha_floor_weight,
):
    if source_alpha_floor_weight > 0.0 and not (bool(target.get("is_front", False)) and bool(getattr(args, "canonical_mvc_source_alpha_floor_skip_front", False))):
        source_alpha_t = canonical_mvc_target_tensor(target, "source_alpha", out, mode="bilinear")
        if source_alpha_t is None:
            source_alpha_t = alpha_t
        source_alpha_t = source_alpha_t.detach().clamp(0.0, 1.0)
        threshold = float(getattr(args, "canonical_mvc_source_alpha_floor_threshold", 0.04))
        softness = max(float(getattr(args, "canonical_mvc_source_alpha_floor_softness", 0.12)), 1e-6)
        mask = ((source_alpha_t - threshold) / softness).clamp(0.0, 1.0)
        mask = mask * mask * (3.0 - 2.0 * mask)
        # Coverage is meaningful only on the target surface. Without this gate,
        # surf_cover preserves source floaters outside the replacement mesh and
        # directly opposes the mesh-outside loss.
        target_surface = canonical_mvc_target_tensor(target, "mesh_alpha", out, mode="bilinear")
        if target_surface is not None:
            mask = mask * target_surface.detach().clamp(0.0, 1.0)
        power = float(getattr(args, "canonical_mvc_source_alpha_floor_power", 1.0))
        if power != 1.0:
            mask = mask.clamp_min(1e-8).pow(power)
        preserve_t = canonical_mvc_target_tensor(target, "source_alpha_preserve", out, mode="bilinear")
        if preserve_t is not None:
            preserve_t = preserve_t.detach().clamp(0.0, 1.0)
            preserve_power = float(getattr(args, "canonical_mvc_source_alpha_preserve_power", 1.0))
            if preserve_power != 1.0:
                preserve_t = preserve_t.clamp_min(1e-8).pow(preserve_power)
            preserve_floor = float(getattr(args, "canonical_mvc_source_alpha_preserve_floor", 0.0))
            mask = (mask * (preserve_floor + (1.0 - preserve_floor) * preserve_t)).clamp(0.0, 1.0)
            stats["source_alpha_preserve"] = _canonical_mvc_report_scalar(
                preserve_t.mean(), defer_monitor_stats
            )
        mask_floor = float(getattr(args, "canonical_mvc_source_alpha_floor_mask_floor", 0.0))
        if mask_floor > 0.0:
            mask = (mask + mask_floor * (mask > 1e-6).to(mask.dtype)).clamp(0.0, 1.0)
        alpha_floor = float(getattr(args, "canonical_mvc_source_alpha_floor", 0.95))
        gap = (source_alpha_t * alpha_floor - alpha_cur).clamp(0.0, 1.0)
        if mask.sum().item() > 0:
            source_alpha_raw = canonical_mvc_masked_mean(gap, mask)
            losses.append(source_alpha_floor_weight * source_alpha_raw)
            stats["source_alpha_floor"] = _canonical_mvc_report_scalar(
                source_alpha_raw, defer_monitor_stats
            )
            stats["source_alpha_floor_mask"] = _canonical_mvc_report_scalar(
                mask.mean(), defer_monitor_stats
            )

    if source_rgb_weight > 0.0 or source_rgb_alpha_floor_weight > 0.0:
        source_rgb_mask_t = canonical_mvc_target_tensor(target, "source_rgb_mask", out, mode="bilinear")
        source_alpha_t_for_rgb = canonical_mvc_target_tensor(target, "source_alpha", out, mode="bilinear")
        if source_rgb_mask_t is None:
            source_rgb_mask_t = source_alpha_t_for_rgb if source_alpha_t_for_rgb is not None else alpha_t
        source_rgb_mask_t = source_rgb_mask_t.detach().clamp(0.0, 1.0)
        active_floor = float(getattr(args, "canonical_mvc_source_rgb_active_mask_floor", 0.0))
        if active_floor > 0.0:
            source_rgb_mask_t = (
                source_rgb_mask_t + active_floor * (source_rgb_mask_t > 1e-6).to(source_rgb_mask_t.dtype)
            ).clamp(0.0, 1.0)
        source_alpha_power = float(getattr(args, "canonical_mvc_source_rgb_source_alpha_power", 0.0))
        if source_alpha_power > 0.0 and source_alpha_t_for_rgb is not None:
            source_alpha_gate = source_alpha_t_for_rgb.detach().clamp(0.0, 1.0)
            if source_alpha_power != 1.0:
                source_alpha_gate = source_alpha_gate.clamp_min(1e-8).pow(source_alpha_power)
            source_alpha_floor = float(getattr(args, "canonical_mvc_source_rgb_source_alpha_floor", 0.0))
            source_rgb_mask_t = (source_rgb_mask_t * (source_alpha_floor + (1.0 - source_alpha_floor) * source_alpha_gate)).clamp(0.0, 1.0)
        if source_rgb_mask_t.sum().item() > 0:
            if source_rgb_weight > 0.0:
                source_rgb_t = canonical_mvc_target_tensor(target, "source_rgb_black", out, mode="bilinear")
                if source_rgb_t is not None:
                    out_source_bg = out
                    if bool(getattr(args, "white_background", True)):
                        out_source_bg = (out - (1.0 - alpha_cur)).clamp(0.0, 1.0)
                    kernel = int(getattr(args, "canonical_mvc_source_rgb_lowpass_kernel", 1))
                    out_source_bg = canonical_mvc_lowpass(out_source_bg, kernel)
                    source_rgb_t = canonical_mvc_lowpass(source_rgb_t, kernel)
                    source_rgb_raw = weighted_l1_loss(out_source_bg, source_rgb_t, source_rgb_mask_t)
                    losses.append(source_rgb_weight * source_rgb_raw)
                    stats["source_rgb"] = _canonical_mvc_report_scalar(
                        source_rgb_raw, defer_monitor_stats
                    )
            if source_rgb_alpha_floor_weight > 0.0 and source_alpha_t_for_rgb is not None:
                source_alpha_t_for_rgb = source_alpha_t_for_rgb.detach().clamp(0.0, 1.0)
                alpha_floor = float(getattr(args, "canonical_mvc_source_rgb_alpha_floor", 0.98))
                source_rgb_alpha_gap = (source_alpha_t_for_rgb * alpha_floor - alpha_cur).clamp(0.0, 1.0)
                source_rgb_alpha_raw = canonical_mvc_masked_mean(source_rgb_alpha_gap, source_rgb_mask_t)
                losses.append(source_rgb_alpha_floor_weight * source_rgb_alpha_raw)
                stats["source_rgb_alpha_floor"] = _canonical_mvc_report_scalar(
                    source_rgb_alpha_raw, defer_monitor_stats
                )
            stats["source_rgb_mask"] = _canonical_mvc_report_scalar(
                source_rgb_mask_t.mean(), defer_monitor_stats
            )


def _teacher_losses(
    teacher_weight, target, out, alpha_t, args, alpha_cur, losses, stats,
    defer_monitor_stats, teacher_alpha_fill_weight,
):
    if teacher_weight > 0.0:
        teacher_t = canonical_mvc_target_tensor(target, "teacher_rgb", out, mode="bilinear")
        if teacher_t is not None:
            teacher_mask = canonical_mvc_target_tensor(target, "teacher_mask", out, mode="bilinear")
            if teacher_mask is None:
                teacher_mask = alpha_t.clamp(0.0, 1.0)
            teacher_mask = teacher_mask.clamp(0.0, 1.0)
            mask_floor = float(getattr(args, "canonical_mvc_teacher_mask_floor", 0.0))
            if mask_floor > 0.0:
                teacher_mask = (mask_floor + (1.0 - mask_floor) * teacher_mask).clamp(0.0, 1.0)
            if bool(getattr(args, "canonical_mvc_teacher_current_alpha_mask", False)):
                teacher_mask = (teacher_mask * alpha_cur.detach().clamp(0.0, 1.0)).clamp(0.0, 1.0)
            if teacher_mask.sum().item() > 0:
                kernel = int(getattr(args, "canonical_mvc_teacher_lowpass_kernel", 1))
                out_low = canonical_mvc_lowpass(out, kernel)
                teacher_low = canonical_mvc_lowpass(teacher_t, kernel)
                low_raw = weighted_l1_loss(out_low, teacher_low, teacher_mask)
                detail_w = float(getattr(args, "canonical_mvc_teacher_detail_weight", 0.0))
                detail_raw = torch.zeros((), device=out.device, dtype=out.dtype)
                if detail_w > 0.0:
                    out_high = out - out_low
                    teacher_high = teacher_t - teacher_low
                    detail_raw = weighted_l1_loss(out_high, teacher_high, teacher_mask)
                view_mult = (
                    float(getattr(args, "canonical_mvc_teacher_front_mult", 1.0))
                    if bool(target.get("is_front", False))
                    else float(getattr(args, "canonical_mvc_teacher_side_mult", 1.0))
                )
                teacher_raw = low_raw + detail_w * detail_raw
                losses.append(teacher_weight * view_mult * teacher_raw)
                stats["teacher"] = _canonical_mvc_report_scalar(teacher_raw, defer_monitor_stats)
                stats["teacher_low"] = _canonical_mvc_report_scalar(low_raw, defer_monitor_stats)
                stats["teacher_detail"] = _canonical_mvc_report_scalar(detail_raw, defer_monitor_stats)
                stats["teacher_mask"] = _canonical_mvc_report_scalar(
                    teacher_mask.mean(), defer_monitor_stats
                )

    if teacher_alpha_fill_weight > 0.0:
        teacher_alpha_mask = canonical_mvc_target_tensor(target, "teacher_alpha_mask", out, mode="bilinear")
        if teacher_alpha_mask is None:
            teacher_alpha_mask = canonical_mvc_target_tensor(target, "teacher_mask", out, mode="bilinear")
        if teacher_alpha_mask is not None:
            teacher_alpha_mask = teacher_alpha_mask.clamp(0.0, 1.0)
            if teacher_alpha_mask.sum().item() > 0:
                alpha_floor = float(getattr(args, "canonical_mvc_teacher_alpha_fill_floor", 0.98))
                alpha_gap = (alpha_floor - alpha_cur).clamp(0.0, 1.0)
                alpha_fill_raw = canonical_mvc_masked_mean(alpha_gap, teacher_alpha_mask)
                view_mult = (
                    float(getattr(args, "canonical_mvc_teacher_front_mult", 1.0))
                    if bool(target.get("is_front", False))
                    else float(getattr(args, "canonical_mvc_teacher_side_mult", 1.0))
                )
                losses.append(teacher_alpha_fill_weight * view_mult * alpha_fill_raw)
                stats["teacher_alpha_fill"] = _canonical_mvc_report_scalar(
                    alpha_fill_raw, defer_monitor_stats
                )
                stats["teacher_alpha_mask"] = _canonical_mvc_report_scalar(
                    teacher_alpha_mask.mean(), defer_monitor_stats
                )


def _mesh_boundary_losses(
    mesh_sil_weight, mesh_edge_weight, mesh_alpha_t_for_boundary, mesh_rgb_mask_t_for_sil,
    args, pkg, gs_human_preserve, stats, defer_monitor_stats, alpha_cur, losses,
):
    if (mesh_sil_weight > 0.0 or mesh_edge_weight > 0.0) and mesh_alpha_t_for_boundary is not None:
        mesh_alpha_t = mesh_alpha_t_for_boundary.clamp(0.0, 1.0).detach()
        trust = mesh_rgb_mask_t_for_sil
        if trust is None:
            trust = mesh_alpha_t
        else:
            trust = trust.clamp(0.0, 1.0)
        power = float(getattr(args, "canonical_mvc_mesh_sil_mask_power", 1.0))
        if power != 1.0:
            trust = trust.clamp_min(1e-8) ** power
        floor = float(getattr(args, "canonical_mvc_mesh_sil_mask_floor", 0.0))
        if floor > 0.0:
            trust = (floor + (1.0 - floor) * trust).clamp(0.0, 1.0)
        preserve_pix = canonical_mvc_sample_gaussian_scalar_from_render_ids(
            pkg, gs_human_preserve, trust
        )
        if preserve_pix is not None:
            trust = trust * (1.0 - preserve_pix.detach().clamp(0.0, 1.0))
            stats["mesh_sil_preserve"] = _canonical_mvc_report_scalar(
                preserve_pix.mean(), defer_monitor_stats
            )
        if mesh_sil_weight > 0.0 and trust.sum().item() > 0:
            mesh_sil_raw = canonical_mvc_masked_mean(torch.abs(alpha_cur - mesh_alpha_t), trust)
            losses.append(mesh_sil_weight * mesh_sil_raw)
            stats["mesh_sil"] = _canonical_mvc_report_scalar(mesh_sil_raw, defer_monitor_stats)
            stats["mesh_sil_mask"] = _canonical_mvc_report_scalar(
                trust.mean(), defer_monitor_stats
            )
        if mesh_edge_weight > 0.0:
            edge_w = canonical_mvc_alpha_edge_map(mesh_alpha_t)
            edge_dilate = int(getattr(args, "canonical_mvc_mesh_edge_dilate", 0))
            if edge_dilate > 1:
                if edge_dilate % 2 == 0:
                    edge_dilate += 1
                edge_w = F.max_pool2d(edge_w.unsqueeze(0), kernel_size=edge_dilate, stride=1, padding=edge_dilate // 2).squeeze(0)
                edge_w = edge_w[..., : alpha_cur.shape[-2], : alpha_cur.shape[-1]]
            edge_smooth = int(getattr(args, "canonical_mvc_mesh_edge_smooth", 0))
            if edge_smooth > 1:
                if edge_smooth % 2 == 0:
                    edge_smooth += 1
                edge_w = F.avg_pool2d(edge_w.unsqueeze(0), kernel_size=edge_smooth, stride=1, padding=edge_smooth // 2).squeeze(0)
                edge_w = edge_w[..., : alpha_cur.shape[-2], : alpha_cur.shape[-1]]
            edge_w = (edge_w * trust.detach()).clamp(0.0, 1.0)
            if edge_w.sum().item() > 0:
                mesh_edge_raw = canonical_mvc_masked_mean(
                    torch.abs(canonical_mvc_alpha_edge_map(alpha_cur) - canonical_mvc_alpha_edge_map(mesh_alpha_t)),
                    edge_w,
                )
                losses.append(mesh_edge_weight * mesh_edge_raw)
                stats["mesh_edge"] = _canonical_mvc_report_scalar(
                    mesh_edge_raw, defer_monitor_stats
                )
                stats["mesh_edge_mask"] = _canonical_mvc_report_scalar(
                    edge_w.mean(), defer_monitor_stats
                )


def _depth_losses(
    args, depth_weight, normal_weight, pkg, out, target, alpha_cur, losses, stats,
    defer_monitor_stats,
):
    prepare_depth_terms = (
        not bool(getattr(args, "fast_skip_zero_weight_prep", False))
        or depth_weight > 0.0
        or normal_weight > 0.0
    )
    if prepare_depth_terms:
        depth_cur, finite_cur = canonical_mvc_prepare_depth(
            pkg.get("depth", None),
            out.shape[-2:],
            device=out.device,
            dtype=out.dtype,
        )
        depth_t = canonical_mvc_target_tensor(target, "depth", out, mode="nearest")
        depth_mask_t = canonical_mvc_target_tensor(target, "depth_mask", out, mode="nearest")
        if depth_cur is not None and depth_t is not None and depth_mask_t is not None:
            alpha_threshold = float(getattr(args, "canonical_mvc_alpha_threshold", 0.02))
            valid = (
                (finite_cur > 0.5)
                & (depth_mask_t > 0.5)
                & (alpha_cur.detach() > alpha_threshold)
            ).to(dtype=out.dtype)
            if valid.sum().item() > 0:
                depth_scale = max(float(getattr(args, "canonical_mvc_depth_scale", 0.05)), 1e-8)
                depth_diff = torch.abs(depth_cur - depth_t) / depth_scale
                robust_cap = float(getattr(args, "canonical_mvc_depth_robust_cap", 0.0))
                if robust_cap > 0.0:
                    depth_diff = depth_diff.clamp(max=robust_cap)
                if depth_weight > 0.0:
                    depth_raw = canonical_mvc_masked_mean(depth_diff, valid)
                    losses.append(depth_weight * depth_raw)
                    stats["depth"] = _canonical_mvc_report_scalar(depth_raw, defer_monitor_stats)
                    stats["depth_valid"] = _canonical_mvc_report_scalar(
                        valid.mean(), defer_monitor_stats
                    )

                if normal_weight > 0.0:
                    normal_cur = canonical_mvc_depth_to_normal(depth_cur, valid)
                    normal_t = canonical_mvc_target_tensor(target, "normal", out, mode="bilinear")
                    if normal_cur is not None and normal_t is not None:
                        dot = (normal_cur * normal_t).sum(dim=0, keepdim=True).clamp(-1.0, 1.0)
                        normal_raw = canonical_mvc_masked_mean(1.0 - dot, valid)
                        losses.append(normal_weight * normal_raw)
                        stats["normal"] = _canonical_mvc_report_scalar(
                            normal_raw, defer_monitor_stats
                        )


def canonical_mvc_monitor_loss(out, pkg, cam, gaussians, pipe, target, args, gs_human_preserve=None):
    losses = []
    stats = {}
    defer_monitor_stats = bool(getattr(args, "fast_defer_monitor_stats", False))

    alpha_weight = float(getattr(args, "canonical_mvc_sil_weight", 0.0))
    depth_weight = float(getattr(args, "canonical_mvc_depth_weight", 0.0))
    normal_weight = float(getattr(args, "canonical_mvc_normal_weight", 0.0))
    rgb_weight = float(getattr(args, "canonical_mvc_rgb_weight", 0.0))
    mesh_rgb_weight = float(getattr(args, "canonical_mvc_mesh_rgb_weight", 0.0))
    material_rgb_weight = float(getattr(args, "canonical_mvc_material_rgb_weight", 0.0))
    mesh_sil_weight = float(getattr(args, "canonical_mvc_mesh_sil_weight", 0.0))
    mesh_edge_weight = float(getattr(args, "canonical_mvc_mesh_edge_weight", 0.0))
    mesh_deficit_weight = float(getattr(args, "canonical_mvc_mesh_deficit_weight", 0.0))
    mesh_deficit_rgb_weight = float(getattr(args, "canonical_mvc_mesh_deficit_rgb_weight", 0.0))
    mesh_extra_weight = float(getattr(args, "canonical_mvc_mesh_extra_weight", 0.0))
    mesh_outside_weight = float(getattr(args, "canonical_mvc_mesh_outside_weight", 0.0))
    mesh_alpha_fill_weight = float(getattr(args, "canonical_mvc_mesh_alpha_fill_weight", 0.0))
    source_alpha_floor_weight = float(getattr(args, "canonical_mvc_source_alpha_floor_weight", 0.0))
    source_rgb_weight = float(getattr(args, "canonical_mvc_source_rgb_weight", 0.0))
    source_rgb_alpha_floor_weight = float(getattr(args, "canonical_mvc_source_rgb_alpha_floor_weight", 0.0))
    teacher_weight = float(getattr(args, "canonical_mvc_teacher_weight", 0.0))
    teacher_alpha_fill_weight = float(getattr(args, "canonical_mvc_teacher_alpha_fill_weight", 0.0))
    online_cleanup_weight = float(getattr(args, "canonical_mvc_online_boundary_cleanup_weight", 0.0))
    online_cleanup_enabled = bool(getattr(args, "use_canonical_mvc_online_boundary_cleanup", False)) and online_cleanup_weight > 0.0
    deform_edge_weight = float(getattr(args, "canonical_mvc_deform_boundary_edge_weight", 0.0))
    deform_tv_weight = float(getattr(args, "canonical_mvc_deform_boundary_tv_weight", 0.0))
    front_mesh_only = bool(target.get("is_front", False)) and bool(
        getattr(args, "canonical_mvc_front_monitor_mesh_only", False)
    )
    if front_mesh_only:
        alpha_weight = 0.0
        depth_weight = 0.0
        normal_weight = 0.0
        rgb_weight = 0.0
        stats["front_mesh_only"] = 1.0
    if (
        alpha_weight <= 0.0
        and depth_weight <= 0.0
        and normal_weight <= 0.0
        and rgb_weight <= 0.0
        and mesh_rgb_weight <= 0.0
        and material_rgb_weight <= 0.0
        and mesh_sil_weight <= 0.0
        and mesh_edge_weight <= 0.0
        and mesh_deficit_weight <= 0.0
        and mesh_deficit_rgb_weight <= 0.0
        and mesh_extra_weight <= 0.0
        and mesh_outside_weight <= 0.0
        and mesh_alpha_fill_weight <= 0.0
        and source_alpha_floor_weight <= 0.0
        and source_rgb_weight <= 0.0
        and source_rgb_alpha_floor_weight <= 0.0
        and teacher_weight <= 0.0
        and not online_cleanup_enabled
        and deform_edge_weight <= 0.0
        and deform_tv_weight <= 0.0
    ):
        return None, stats

    alpha_t = canonical_mvc_target_tensor(target, "alpha", out, mode="bilinear")
    if alpha_t is None:
        return None, stats

    alpha_cur = render_gaussian_alpha_map(gaussians, cam, pipe).to(device=out.device, dtype=out.dtype)
    if alpha_cur.shape[-2:] != out.shape[-2:]:
        alpha_cur = F.interpolate(alpha_cur.unsqueeze(0), size=out.shape[-2:], mode="bilinear", align_corners=False).squeeze(0)
    alpha_cur = alpha_cur.clamp(0.0, 1.0)

    _source_losses(
        source_alpha_floor_weight, target, args, out, alpha_t, stats, defer_monitor_stats,
        alpha_cur, losses, source_rgb_weight, source_rgb_alpha_floor_weight,
    )

    if alpha_weight > 0.0:
        sil_raw = torch.abs(alpha_cur - alpha_t).mean()
        losses.append(alpha_weight * sil_raw)
        stats["sil"] = _canonical_mvc_report_scalar(sil_raw, defer_monitor_stats)

    if rgb_weight > 0.0:
        rgb_t = canonical_mvc_target_tensor(target, "rgb", out, mode="bilinear")
        if rgb_t is not None:
            rgb_raw = weighted_l1_loss(out, rgb_t, alpha_t.clamp(0.0, 1.0))
            losses.append(rgb_weight * rgb_raw)
            stats["rgb"] = _canonical_mvc_report_scalar(rgb_raw, defer_monitor_stats)

    _teacher_losses(
        teacher_weight, target, out, alpha_t, args, alpha_cur, losses, stats,
        defer_monitor_stats, teacher_alpha_fill_weight,
    )

    mesh_alpha_t_for_boundary = None
    mesh_rgb_mask_t_for_sil = None
    if (
        mesh_rgb_weight > 0.0
        or material_rgb_weight > 0.0
        or mesh_sil_weight > 0.0
        or mesh_edge_weight > 0.0
        or mesh_deficit_weight > 0.0
        or mesh_deficit_rgb_weight > 0.0
        or mesh_extra_weight > 0.0
        or mesh_outside_weight > 0.0
        or mesh_alpha_fill_weight > 0.0
        or online_cleanup_enabled
    ):
        mesh_rgb_t = canonical_mvc_target_tensor(target, "mesh_rgb", out, mode="bilinear")
        mesh_alpha_t = canonical_mvc_target_tensor(target, "mesh_alpha", out, mode="bilinear")
        mesh_alpha_t_for_boundary = mesh_alpha_t
        mesh_rgb_mask_t_for_sil = canonical_mvc_target_tensor(target, "mesh_rgb_mask", out, mode="bilinear")
        if mesh_rgb_weight > 0.0 and mesh_rgb_t is not None and mesh_alpha_t is not None:
            kernel = int(getattr(args, "canonical_mvc_mesh_rgb_lowpass_kernel", 1))
            out_rgb = canonical_mvc_lowpass(out, kernel)
            mesh_rgb_t = canonical_mvc_lowpass(mesh_rgb_t, kernel)
            mesh_alpha_gate_power = float(getattr(args, "canonical_mvc_mesh_rgb_alpha_cur_power", 1.0))
            alpha_gate = alpha_cur.detach().clamp(0.0, 1.0)
            if mesh_alpha_gate_power <= 0.0:
                alpha_gate = torch.ones_like(alpha_gate)
            elif abs(mesh_alpha_gate_power - 1.0) > 1e-8:
                alpha_gate = alpha_gate.pow(mesh_alpha_gate_power)
            mesh_weight = (mesh_alpha_t.clamp(0.0, 1.0) * alpha_gate).clamp(0.0, 1.0)
            mesh_rgb_mask_t = mesh_rgb_mask_t_for_sil
            if mesh_rgb_mask_t is not None:
                mesh_weight = (mesh_weight * mesh_rgb_mask_t.clamp(0.0, 1.0)).clamp(0.0, 1.0)
                stats["mesh_rgb_mask"] = _canonical_mvc_report_scalar(
                    mesh_rgb_mask_t.mean(), defer_monitor_stats
                )
            mesh_rgb_l1_raw = weighted_l1_loss(out_rgb, mesh_rgb_t, mesh_weight)
            mesh_rgb_ssim_weight = float(
                np.clip(getattr(args, "canonical_mvc_mesh_rgb_ssim_weight", 0.0), 0.0, 1.0)
            )
            if mesh_rgb_ssim_weight > 0.0:
                ssim_out, ssim_target = masked_ssim_inputs(
                    out_rgb,
                    mesh_rgb_t,
                    mesh_weight.detach(),
                )
                mesh_rgb_ssim_raw = 1.0 - ssim(
                    ssim_out.unsqueeze(0),
                    ssim_target.unsqueeze(0),
                )
                mesh_rgb_raw = (
                    (1.0 - mesh_rgb_ssim_weight) * mesh_rgb_l1_raw
                    + mesh_rgb_ssim_weight * mesh_rgb_ssim_raw
                )
                stats["mesh_rgb_ssim"] = _canonical_mvc_report_scalar(
                    mesh_rgb_ssim_raw, defer_monitor_stats
                )
            else:
                mesh_rgb_raw = mesh_rgb_l1_raw
            mesh_rgb_gradient_weight = max(
                float(getattr(args, "canonical_mvc_mesh_rgb_gradient_weight", 0.0)),
                0.0,
            )
            if mesh_rgb_gradient_weight > 0.0:
                mesh_rgb_gradient_raw = weighted_image_gradient_loss(
                    out_rgb,
                    mesh_rgb_t,
                    mesh_weight,
                )
                mesh_rgb_raw = mesh_rgb_raw + mesh_rgb_gradient_weight * mesh_rgb_gradient_raw
                stats["mesh_rgb_gradient"] = _canonical_mvc_report_scalar(
                    mesh_rgb_gradient_raw, defer_monitor_stats
                )
            spurious_gradient_weight = max(
                float(getattr(args, "canonical_mvc_mesh_rgb_spurious_gradient_weight", 0.0)),
                0.0,
            )
            spurious_after_split = bool(
                getattr(args, "canonical_mvc_mesh_rgb_spurious_gradient_after_split", False)
            )
            spurious_active = (
                spurious_gradient_weight > 0.0
                and (
                    not spurious_after_split
                    or bool(getattr(gaussians, "_selective_app_split_done", False))
                )
            )
            if spurious_active:
                spurious_gradient_raw = weighted_spurious_gradient_loss(
                    out_rgb,
                    mesh_rgb_t,
                    mesh_weight,
                    margin=float(getattr(args, "canonical_mvc_mesh_rgb_spurious_gradient_margin", 0.01)),
                )
                mesh_rgb_raw = mesh_rgb_raw + spurious_gradient_weight * spurious_gradient_raw
                stats["mesh_rgb_spurious_gradient"] = _canonical_mvc_report_scalar(
                    spurious_gradient_raw, defer_monitor_stats
                )
            mesh_rgb_term = mesh_rgb_weight * mesh_rgb_raw
            losses.append(mesh_rgb_term)
            stats["mesh_rgb"] = _canonical_mvc_report_scalar(mesh_rgb_raw, defer_monitor_stats)
            stats["mesh_rgb_l1"] = _canonical_mvc_report_scalar(mesh_rgb_l1_raw, defer_monitor_stats)
            stats["_mesh_rgb_term"] = mesh_rgb_term
            if bool(getattr(args, "use_selective_app_split", False)):
                detail_kernel = int(getattr(args, "selective_app_split_detail_kernel", 9))
                if detail_kernel % 2 == 0:
                    detail_kernel += 1
                out_detail = out_rgb - canonical_mvc_lowpass(out_rgb, detail_kernel)
                target_detail = mesh_rgb_t - canonical_mvc_lowpass(mesh_rgb_t, detail_kernel)
                stats["_mesh_rgb_split_term"] = weighted_l1_loss(
                    out_detail,
                    target_detail,
                    mesh_weight,
                )

        if material_rgb_weight > 0.0 and mesh_rgb_t is not None and mesh_alpha_t is not None:
            material_rgb_mask_t = canonical_mvc_target_tensor(target, "material_rgb_mask", out, mode="bilinear")
            if material_rgb_mask_t is not None:
                material_rgb_mask_t = material_rgb_mask_t.detach().clamp(0.0, 1.0)
                material_alpha_gate_power = float(getattr(args, "canonical_mvc_material_rgb_alpha_cur_power", 1.0))
                material_alpha_gate = alpha_cur.detach().clamp(0.0, 1.0)
                if material_alpha_gate_power <= 0.0:
                    material_alpha_gate = torch.ones_like(material_alpha_gate)
                elif abs(material_alpha_gate_power - 1.0) > 1e-8:
                    material_alpha_gate = material_alpha_gate.pow(material_alpha_gate_power)
                material_weight = (mesh_alpha_t.clamp(0.0, 1.0) * material_alpha_gate * material_rgb_mask_t).clamp(0.0, 1.0)
                if material_weight.sum().item() > 0:
                    kernel = int(getattr(args, "canonical_mvc_material_rgb_lowpass_kernel", 1))
                    out_rgb = canonical_mvc_lowpass(out, kernel)
                    mesh_rgb_material_t = canonical_mvc_lowpass(mesh_rgb_t, kernel)
                    material_rgb_raw = weighted_l1_loss(out_rgb, mesh_rgb_material_t, material_weight)
                    losses.append(material_rgb_weight * material_rgb_raw)
                    stats["material_rgb"] = _canonical_mvc_report_scalar(
                        material_rgb_raw, defer_monitor_stats
                    )
                    stats["material_rgb_mask"] = _canonical_mvc_report_scalar(
                        material_rgb_mask_t.mean(), defer_monitor_stats
                    )

    if mesh_alpha_fill_weight > 0.0 and mesh_alpha_t_for_boundary is not None:
        mesh_alpha_t = mesh_alpha_t_for_boundary.clamp(0.0, 1.0).detach()
        fill_raw, fill_mask = canonical_mvc_mesh_alpha_fill_loss(mesh_alpha_t, alpha_cur, args)
        if fill_raw is not None:
            losses.append(mesh_alpha_fill_weight * fill_raw)
            stats["mesh_alpha_fill"] = _canonical_mvc_report_scalar(fill_raw, defer_monitor_stats)
            if fill_mask is not None:
                stats["mesh_alpha_fill_mask"] = _canonical_mvc_report_scalar(
                    fill_mask.mean(), defer_monitor_stats
                )

    if (mesh_deficit_weight > 0.0 or mesh_deficit_rgb_weight > 0.0 or mesh_extra_weight > 0.0 or mesh_outside_weight > 0.0) and mesh_alpha_t_for_boundary is not None:
        mesh_alpha_t = mesh_alpha_t_for_boundary.clamp(0.0, 1.0).detach()
        trust = mesh_rgb_mask_t_for_sil
        if trust is None:
            trust = mesh_alpha_t
        else:
            trust = trust.clamp(0.0, 1.0)
        deform_t = canonical_mvc_target_tensor(target, "deform_flow", out, mode="bilinear")
        deficit_w, deficit = canonical_mvc_mesh_deficit_weight(mesh_alpha_t, alpha_cur, trust, deform_t, args)
        if deficit_w is not None and deficit_w.sum().item() > 0:
            if mesh_deficit_weight > 0.0:
                deficit_raw = canonical_mvc_masked_mean((mesh_alpha_t - alpha_cur).clamp(0.0, 1.0), deficit_w)
                losses.append(mesh_deficit_weight * deficit_raw)
                stats["mesh_deficit"] = _canonical_mvc_report_scalar(
                    deficit_raw, defer_monitor_stats
                )
                stats["mesh_deficit_mask"] = _canonical_mvc_report_scalar(
                    deficit_w.mean(), defer_monitor_stats
                )
            if mesh_deficit_rgb_weight > 0.0:
                mesh_rgb_t = canonical_mvc_target_tensor(target, "mesh_rgb", out, mode="bilinear")
                if mesh_rgb_t is not None:
                    kernel = int(getattr(args, "canonical_mvc_mesh_deficit_rgb_lowpass_kernel", 7))
                    out_rgb = canonical_mvc_lowpass(out, kernel)
                    mesh_rgb_t = canonical_mvc_lowpass(mesh_rgb_t, kernel)
                    rgb_raw = weighted_l1_loss(out_rgb, mesh_rgb_t, deficit_w)
                    losses.append(mesh_deficit_rgb_weight * rgb_raw)
                    stats["mesh_deficit_rgb"] = _canonical_mvc_report_scalar(
                        rgb_raw, defer_monitor_stats
                    )
        if mesh_extra_weight > 0.0:
            extra = (alpha_cur - mesh_alpha_t).clamp(0.0, 1.0)
            extra_mask = extra.detach()
            if trust is not None:
                extra_mask = extra_mask * trust.detach().clamp(0.0, 1.0)
            if extra_mask.sum().item() > 0:
                extra_raw = canonical_mvc_masked_mean(extra, extra_mask)
                losses.append(mesh_extra_weight * extra_raw)
                stats["mesh_extra"] = _canonical_mvc_report_scalar(extra_raw, defer_monitor_stats)
                stats["mesh_extra_mask"] = _canonical_mvc_report_scalar(
                    extra_mask.mean(), defer_monitor_stats
                )
        if mesh_outside_weight > 0.0:
            outside_w, _outside_detached = canonical_mvc_mesh_outside_weight(mesh_alpha_t, alpha_cur, args)
            if outside_w is not None and outside_w.sum().item() > 0:
                # Select pixels with detached alpha, but optimize the live residual.
                # The old path used a detached residual and produced no gradient.
                outside_live = (alpha_cur - mesh_alpha_t).clamp(0.0, 1.0)
                outside_mask = outside_w.detach().clamp(0.0, 1.0)
                preserve_pix = canonical_mvc_sample_gaussian_scalar_from_render_ids(
                    pkg, gs_human_preserve, outside_mask
                )
                if preserve_pix is not None:
                    outside_mask = outside_mask * (1.0 - preserve_pix.detach().clamp(0.0, 1.0))
                outside_raw = canonical_mvc_masked_mean(outside_live, outside_mask)
                losses.append(mesh_outside_weight * outside_raw)
                stats["mesh_outside"] = _canonical_mvc_report_scalar(
                    outside_raw, defer_monitor_stats
                )
                stats["mesh_outside_mask"] = _canonical_mvc_report_scalar(
                    outside_mask.mean(), defer_monitor_stats
                )
        if online_cleanup_enabled:
            cleanup_w, _outside_detached = canonical_mvc_mesh_outside_weight(mesh_alpha_t, alpha_cur, args)
            if cleanup_w is not None and cleanup_w.sum().item() > 0:
                extra_live = (alpha_cur - mesh_alpha_t).clamp(0.0, 1.0)
                cleanup_mask = cleanup_w.detach().clamp(0.0, 1.0)
                preserve_pix = canonical_mvc_sample_gaussian_scalar_from_render_ids(pkg, gs_human_preserve, cleanup_mask)
                if preserve_pix is not None:
                    hard_thr = float(getattr(args, "canonical_mvc_online_boundary_cleanup_preserve_hard_threshold", 1.1))
                    preserve_power = float(getattr(args, "canonical_mvc_online_boundary_cleanup_preserve_power", 1.0))
                    protect = preserve_pix.clamp(0.0, 1.0)
                    soft = (1.0 - protect).clamp(0.0, 1.0)
                    if preserve_power != 1.0:
                        soft = soft.clamp_min(1e-8).pow(preserve_power)
                    if hard_thr <= 1.0:
                        soft = torch.where(protect >= hard_thr, torch.zeros_like(soft), soft)
                    cleanup_mask = cleanup_mask * soft
                    stats["online_boundary_preserve"] = _canonical_mvc_report_scalar(
                        protect.mean(), defer_monitor_stats
                    )
                floor = float(getattr(args, "canonical_mvc_online_boundary_cleanup_mask_floor", 0.0))
                if floor > 0.0:
                    cleanup_mask = (cleanup_mask + floor * (cleanup_mask > 1e-6).to(cleanup_mask.dtype)).clamp(0.0, 1.0)
                if cleanup_mask.sum().item() > 0:
                    cleanup_raw = canonical_mvc_masked_mean(extra_live, cleanup_mask)
                    losses.append(online_cleanup_weight * cleanup_raw)
                    stats["online_boundary_cleanup"] = _canonical_mvc_report_scalar(
                        cleanup_raw, defer_monitor_stats
                    )
                    stats["online_boundary_cleanup_mask"] = _canonical_mvc_report_scalar(
                        cleanup_mask.mean(), defer_monitor_stats
                    )

    _mesh_boundary_losses(
        mesh_sil_weight, mesh_edge_weight, mesh_alpha_t_for_boundary, mesh_rgb_mask_t_for_sil,
        args, pkg, gs_human_preserve, stats, defer_monitor_stats, alpha_cur, losses,
    )

    if deform_edge_weight > 0.0 or deform_tv_weight > 0.0:
        mesh_alpha_t = mesh_alpha_t_for_boundary if mesh_alpha_t_for_boundary is not None else canonical_mvc_target_tensor(target, "mesh_alpha", out, mode="bilinear")
        deform_t = canonical_mvc_target_tensor(target, "deform_flow", out, mode="bilinear")
        boundary_w = canonical_mvc_deform_boundary_weight(mesh_alpha_t, deform_t, args)
        if boundary_w is not None and boundary_w.sum().item() > 0:
            alpha_edge = canonical_mvc_alpha_edge_map(alpha_cur)
            mesh_edge = canonical_mvc_alpha_edge_map(mesh_alpha_t.clamp(0.0, 1.0)).detach()
            edge_raw = canonical_mvc_masked_mean(torch.abs(alpha_edge - mesh_edge), boundary_w)
            if deform_edge_weight > 0.0:
                losses.append(deform_edge_weight * edge_raw)
                stats["deform_edge"] = _canonical_mvc_report_scalar(edge_raw, defer_monitor_stats)
            if deform_tv_weight > 0.0:
                tv_raw = canonical_mvc_weighted_alpha_tv(alpha_cur, boundary_w)
                if tv_raw is not None:
                    losses.append(deform_tv_weight * tv_raw)
                    stats["deform_tv"] = _canonical_mvc_report_scalar(tv_raw, defer_monitor_stats)
            stats["deform_boundary_w"] = _canonical_mvc_report_scalar(
                boundary_w.mean(), defer_monitor_stats
            )

    _depth_losses(
        args, depth_weight, normal_weight, pkg, out, target, alpha_cur, losses, stats,
        defer_monitor_stats,
    )

    if not losses:
        return None, stats
    return sum(losses), stats


def render_gaussian_alpha_map(gaussians, cam, pipe):
    colors = torch.ones((gaussians.get_xyz.shape[0], 3), device=gaussians.get_xyz.device, dtype=gaussians.get_xyz.dtype)
    black = torch.zeros((3,), device=gaussians.get_xyz.device, dtype=gaussians.get_xyz.dtype)
    alpha_rgb = render_precomputed_color_tensor(gaussians, cam, colors, black, pipe).clamp(0.0, 1.0)
    return alpha_rgb.mean(dim=0, keepdim=True).clamp(0.0, 1.0)


def masked_ssim_inputs(pred, gt, keep_mask):
    if keep_mask is None:
        return pred, gt
    if keep_mask.shape[-2:] != pred.shape[-2:]:
        keep_mask = F.interpolate(
            keep_mask.unsqueeze(0),
            size=pred.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    keep_mask = keep_mask.to(device=pred.device, dtype=pred.dtype).clamp(0.0, 1.0)
    pred_masked = pred * keep_mask + gt.detach() * (1.0 - keep_mask)
    return pred_masked, gt


def canonical_mvc_prepare_depth(depth, target_hw, device, dtype):
    if depth is None:
        return None, None
    depth = depth.to(device=device, dtype=dtype)
    if depth.dim() == 2:
        depth = depth.unsqueeze(0)
    elif depth.dim() == 3 and depth.shape[0] != 1:
        depth = depth[:1]
    elif depth.dim() == 4:
        depth = depth[0, :1]
    if depth.shape[-2:] != target_hw:
        finite = torch.isfinite(depth).to(dtype=dtype)
        safe = torch.where(torch.isfinite(depth), depth, torch.zeros_like(depth))
        safe = F.interpolate(safe.unsqueeze(0), size=target_hw, mode="nearest").squeeze(0)
        finite = F.interpolate(finite.unsqueeze(0), size=target_hw, mode="nearest").squeeze(0) > 0.5
        return safe, finite.to(dtype=dtype)
    finite = torch.isfinite(depth)
    depth = torch.where(finite, depth, torch.zeros_like(depth))
    return depth, finite.to(dtype=dtype)


def canonical_mvc_depth_to_normal(depth, valid_mask=None):
    if depth is None:
        return None
    if depth.dim() == 2:
        depth = depth.unsqueeze(0)
    depth = depth[:1]
    d = torch.where(torch.isfinite(depth), depth, torch.zeros_like(depth))
    padded = F.pad(d.unsqueeze(0), (1, 1, 1, 1), mode="replicate").squeeze(0)
    dzdx = 0.5 * (padded[:, 1:-1, 2:] - padded[:, 1:-1, :-2])
    dzdy = 0.5 * (padded[:, 2:, 1:-1] - padded[:, :-2, 1:-1])
    normal = torch.cat([-dzdx, -dzdy, torch.ones_like(d)], dim=0)
    normal = F.normalize(normal, dim=0, eps=1e-6)
    if valid_mask is not None:
        if valid_mask.dim() == 2:
            valid_mask = valid_mask.unsqueeze(0)
        normal = normal * valid_mask[:1].to(device=normal.device, dtype=normal.dtype)
    return normal.clamp(-1.0, 1.0)


def canonical_mvc_deform_boundary_weight(mesh_alpha, deform_map, args):
    if mesh_alpha is None or deform_map is None:
        return None
    edge = canonical_mvc_alpha_edge_map(mesh_alpha)
    flow = deform_map.to(device=edge.device, dtype=edge.dtype).clamp(0.0, 1.0)
    if flow.shape[-2:] != edge.shape[-2:]:
        flow = F.interpolate(flow.unsqueeze(0), size=edge.shape[-2:], mode="bilinear", align_corners=False).squeeze(0)
    power = float(getattr(args, "canonical_mvc_deform_boundary_flow_power", 1.0))
    if power != 1.0:
        flow = flow.clamp_min(1e-8).pow(power)
    weight = (edge * flow).clamp(0.0, 1.0)
    dilate_k = int(getattr(args, "canonical_mvc_deform_boundary_dilate", 0))
    if dilate_k > 1:
        if dilate_k % 2 == 0:
            dilate_k += 1
        weight = F.max_pool2d(weight.unsqueeze(0), kernel_size=dilate_k, stride=1, padding=dilate_k // 2).squeeze(0)
    smooth_k = int(getattr(args, "canonical_mvc_deform_boundary_smooth", 0))
    if smooth_k > 1:
        weight = canonical_mvc_lowpass(weight, smooth_k)
    return weight.clamp(0.0, 1.0)


def canonical_mvc_weighted_alpha_tv(alpha, weight):
    if weight is None or weight.sum().item() <= 0:
        return None
    dx = torch.abs(alpha[..., :, 1:] - alpha[..., :, :-1])
    wx = 0.5 * (weight[..., :, 1:] + weight[..., :, :-1])
    dy = torch.abs(alpha[..., 1:, :] - alpha[..., :-1, :])
    wy = 0.5 * (weight[..., 1:, :] + weight[..., :-1, :])
    denom = (wx.sum() + wy.sum()).clamp_min(1e-8)
    return ((dx * wx).sum() + (dy * wy).sum()) / denom


def canonical_mvc_mesh_deficit_weight(mesh_alpha, alpha_cur, trust, deform_map, args):
    if mesh_alpha is None or alpha_cur is None:
        return None, None
    mesh_alpha = mesh_alpha.clamp(0.0, 1.0).detach()
    alpha_ref = alpha_cur.detach().clamp(0.0, 1.0)
    deficit = (mesh_alpha - alpha_ref).clamp(0.0, 1.0)
    if deficit.sum().item() <= 0:
        return None, deficit

    weight = deficit
    if trust is not None:
        weight = weight * trust.detach().clamp(0.0, 1.0)
    if deform_map is not None:
        flow = deform_map.to(device=weight.device, dtype=weight.dtype).clamp(0.0, 1.0)
        if flow.shape[-2:] != weight.shape[-2:]:
            flow = F.interpolate(flow.unsqueeze(0), size=weight.shape[-2:], mode="bilinear", align_corners=False).squeeze(0)
        flow_power = float(getattr(args, "canonical_mvc_mesh_deficit_flow_power", 1.0))
        if flow_power != 1.0:
            flow = flow.clamp_min(1e-8).pow(flow_power)
        flow_floor = float(getattr(args, "canonical_mvc_mesh_deficit_flow_floor", 0.0))
        if flow_floor > 0.0:
            flow = (flow_floor + (1.0 - flow_floor) * flow).clamp(0.0, 1.0)
        weight = weight * flow

    power = float(getattr(args, "canonical_mvc_mesh_deficit_mask_power", 1.0))
    if power != 1.0:
        weight = weight.clamp_min(1e-8).pow(power)

    dilate_k = int(getattr(args, "canonical_mvc_mesh_deficit_dilate", 0))
    if dilate_k > 1:
        if dilate_k % 2 == 0:
            dilate_k += 1
        weight = F.max_pool2d(weight.unsqueeze(0), kernel_size=dilate_k, stride=1, padding=dilate_k // 2).squeeze(0)
    smooth_k = int(getattr(args, "canonical_mvc_mesh_deficit_smooth", 0))
    if smooth_k > 1:
        weight = canonical_mvc_lowpass(weight, smooth_k)
    floor = float(getattr(args, "canonical_mvc_mesh_deficit_mask_floor", 0.0))
    if floor > 0.0:
        positive = (weight > 1e-6).to(dtype=weight.dtype)
        weight = (weight + floor * positive).clamp(0.0, 1.0)
    return weight.clamp(0.0, 1.0), deficit


def canonical_mvc_mesh_alpha_fill_loss(mesh_alpha, alpha_cur, args):
    if mesh_alpha is None or alpha_cur is None:
        return None, None
    mesh_alpha = mesh_alpha.detach().clamp(0.0, 1.0)
    alpha_cur = alpha_cur.clamp(0.0, 1.0)
    threshold = float(getattr(args, "canonical_mvc_mesh_alpha_fill_mask_threshold", 0.25))
    softness = max(float(getattr(args, "canonical_mvc_mesh_alpha_fill_mask_softness", 0.20)), 1e-6)
    mask = ((mesh_alpha - threshold) / softness).clamp(0.0, 1.0)
    power = float(getattr(args, "canonical_mvc_mesh_alpha_fill_mask_power", 1.0))
    if power != 1.0:
        mask = mask.clamp_min(1e-8).pow(power)
    k = int(getattr(args, "canonical_mvc_mesh_alpha_fill_dilate", 0))
    if k > 1:
        if k % 2 == 0:
            k += 1
        mask = F.max_pool2d(mask.unsqueeze(0), kernel_size=k, stride=1, padding=k // 2).squeeze(0)
        mask = mask[..., : alpha_cur.shape[-2], : alpha_cur.shape[-1]].clamp(0.0, 1.0)
    k = int(getattr(args, "canonical_mvc_mesh_alpha_fill_smooth", 0))
    if k > 1:
        if k % 2 == 0:
            k += 1
        mask = F.avg_pool2d(mask.unsqueeze(0), kernel_size=k, stride=1, padding=k // 2).squeeze(0)
        mask = mask[..., : alpha_cur.shape[-2], : alpha_cur.shape[-1]].clamp(0.0, 1.0)
    floor = float(getattr(args, "canonical_mvc_mesh_alpha_fill_mask_floor", 0.0))
    if floor > 0.0:
        positive = (mask > 1e-6).to(dtype=mask.dtype)
        mask = (mask + floor * positive).clamp(0.0, 1.0)
    if mask.sum().item() <= 0:
        return None, mask
    alpha_floor = float(getattr(args, "canonical_mvc_mesh_alpha_fill_floor", 0.98))
    alpha_gap = (alpha_floor - alpha_cur).clamp_min(0.0) / max(alpha_floor, 1e-6)
    return canonical_mvc_masked_mean(alpha_gap, mask), mask


def _canonical_mvc_report_scalar(value, defer_to_iteration_end=False):
    """Keep metric-only CUDA scalars asynchronous until the view loop is done."""
    if not torch.is_tensor(value):
        return float(value)
    value = value.detach()
    if defer_to_iteration_end:
        return value
    return float(value.item())


def _materialize_deferred_scalar_lists(stat_lists):
    """Convert all deferred scalar metrics with one device-to-host synchronization."""
    pending = []
    destinations = []
    for values in stat_lists:
        for index, value in enumerate(values):
            if torch.is_tensor(value):
                if value.numel() != 1:
                    raise ValueError("Deferred monitor statistics must be scalar tensors")
                pending.append(value.detach().reshape(()))
                destinations.append((values, index))
    if not pending:
        return
    realized = torch.stack(pending).cpu().tolist()
    for (values, index), value in zip(destinations, realized):
        values[index] = float(value)


@torch.no_grad()
def cache_canonical_mvc_targets_on_device(targets, device):
    if targets is None:
        return None
    tensor_count = 0
    byte_count = 0
    for target in targets:
        for key, value in list(target.items()):
            if not torch.is_tensor(value):
                continue
            if value.is_floating_point():
                value = value.to(device=device, dtype=torch.float32)
            else:
                value = value.to(device=device)
            target[key] = value
            tensor_count += 1
            byte_count += value.numel() * value.element_size()
    print(
        f"[INFO] Cached canonical MVC targets on {device}: "
        f"tensors={tensor_count}, memory={byte_count / (1024 ** 2):.1f} MiB"
    )
    return targets
