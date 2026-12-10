"""Qualified canonical-MVC external-teacher target loading for RouteCore."""

from __future__ import annotations

import os


def canonical_mvc_load_external_teacher_target(view_i, item_name, ref_rgb, args):
    weight = float(getattr(args, "canonical_mvc_teacher_weight", 0.0))
    root = str(getattr(args, "canonical_mvc_teacher_image_dir", "") or "")
    if weight <= 0.0 or not root:
        return None
    cam_id = canonical_mvc_cam_id_from_item_name(item_name, fallback=view_i)
    image_pattern = str(getattr(args, "canonical_mvc_teacher_image_pattern", "cam_{cam:02d}_teacher.png"))
    mask_pattern = str(getattr(args, "canonical_mvc_teacher_mask_pattern", "cam_{cam:02d}_detail_mask.png"))
    alpha_mask_pattern = str(getattr(args, "canonical_mvc_teacher_alpha_mask_pattern", "") or "")
    image_path = canonical_mvc_format_cam_path(root, image_pattern, cam_id, item_name)
    if not image_path or not os.path.exists(image_path):
        print(f"[WARN] Canonical MVC teacher image missing for {item_name}: {image_path}")
        return None
    mask_root = str(getattr(args, "canonical_mvc_teacher_mask_dir", "") or "")
    mask_path = canonical_mvc_format_cam_path(mask_root, mask_pattern, cam_id, item_name) if mask_root else ""
    teacher_rgb = load_rgb_tensor_resized(image_path, ref_rgb.shape[-1], ref_rgb.shape[-2]).detach().cpu().half()
    out = {
        "teacher_rgb": teacher_rgb,
        "teacher_image_path": image_path,
    }
    if mask_path and os.path.exists(mask_path):
        out["teacher_mask"] = load_gray_tensor_resized(mask_path, ref_rgb.shape[-1], ref_rgb.shape[-2]).detach().cpu().half()
        out["teacher_mask_path"] = mask_path
    elif mask_root:
        print(f"[WARN] Canonical MVC teacher mask missing for {item_name}: {mask_path}")
    alpha_mask_path = canonical_mvc_format_cam_path(mask_root, alpha_mask_pattern, cam_id, item_name) if mask_root and alpha_mask_pattern else ""
    if alpha_mask_path and os.path.exists(alpha_mask_path):
        out["teacher_alpha_mask"] = load_gray_tensor_resized(alpha_mask_path, ref_rgb.shape[-1], ref_rgb.shape[-2]).detach().cpu().half()
        out["teacher_alpha_mask_path"] = alpha_mask_path
    return out


__all__ = ["canonical_mvc_load_external_teacher_target"]
