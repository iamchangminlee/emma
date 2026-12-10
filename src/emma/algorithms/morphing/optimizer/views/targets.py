"""Load the target images, flow, and per-Gaussian masks."""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import ToTensor

from emma.algorithms.morphing.optimizer.views.cameras import (
    canonical_mvc_cam_id_from_item_name,
    canonical_mvc_format_cam_path,
)


def load_rgb_tensor_resized(path, width, height):
    image = Image.open(path).convert("RGB")
    if image.size != (int(width), int(height)):
        image = image.resize((int(width), int(height)), Image.Resampling.LANCZOS)
    return ToTensor()(image).to("cuda")


def load_gray_tensor_resized(path, width, height):
    image = Image.open(path).convert("L")
    if image.size != (int(width), int(height)):
        image = image.resize((int(width), int(height)), Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None].to("cuda")


@torch.no_grad()
def load_static_gaussian_scalar_map(
    path, gaussians, device, default=0.0, name="gaussian_map", value_range=(0.0, 1.0),
    require_exact=False,
):
    """Load one scalar per Gaussian.

    Route/confidence maps use the default [0, 1] range. Physical quantities
    such as source log-scale must pass value_range=None to retain signed
    values.
    """
    path = str(path or "")
    if not path:
        return None
    arr = np.load(path).astype(np.float32).reshape(-1)
    n = int(gaussians.get_xyz.shape[0])
    if require_exact and int(arr.shape[0]) != n:
        raise RuntimeError(
            f"{name} cardinality mismatch: {path} has N={arr.shape[0]}, expected N={n}; "
            "production routes are never padded or truncated"
        )
    out = torch.full((n,), float(default), dtype=torch.float32, device=device)
    m = min(n, int(arr.shape[0]))
    if m > 0:
        values = torch.from_numpy(arr[:m]).to(device=device, dtype=torch.float32)
        if value_range is not None:
            values = values.clamp(float(value_range[0]), float(value_range[1]))
        out[:m] = values
    print(
        f"[INFO] Loaded {name}: path={path}, values={arr.shape[0]}, N={n}, "
        f"mean={float(out.mean().item()):.4f}, min={float(out.min().item()):.4f}, "
        f"max={float(out.max().item()):.4f}"
    )
    return out


@torch.no_grad()
def load_static_gaussian_rgb_map(
    path, gaussians, device, default=0.5, name="gaussian_rgb_map", value_range=(0.0, 1.0)
):
    path = str(path or "")
    if not path:
        return None
    arr = np.load(path).astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise RuntimeError(f"{name} must have shape [N,3], got {arr.shape}: {path}")
    n = int(gaussians.get_xyz.shape[0])
    out = torch.full((n, 3), float(default), dtype=torch.float32, device=device)
    m = min(n, int(arr.shape[0]))
    if m > 0:
        values = torch.from_numpy(arr[:m]).to(device=device, dtype=torch.float32)
        if value_range is not None:
            values = values.clamp(float(value_range[0]), float(value_range[1]))
        out[:m] = values
    mean_rgb = out.mean(dim=0).detach().cpu().numpy().round(4).tolist()
    print(f"[INFO] Loaded {name}: path={path}, values={arr.shape[0]}, N={n}, mean_rgb={mean_rgb}")
    return out


def canonical_mvc_target_foreground(gt, args):
    gt = gt.clamp(0.0, 1.0)
    signal = (1.0 - gt).amax(dim=0, keepdim=True)
    threshold = float(getattr(args, "canonical_mvc_front_focus_fg_threshold", 0.03))
    softness = max(float(getattr(args, "canonical_mvc_front_focus_fg_softness", 0.05)), 1e-6)
    fg = ((signal - threshold) / softness).clamp(0.0, 1.0)
    k = int(getattr(args, "canonical_mvc_front_focus_fg_dilate", 0))
    if k > 1:
        fg = F.max_pool2d(fg.unsqueeze(0), kernel_size=k, stride=1, padding=k // 2).squeeze(0)
        fg = fg[..., : gt.shape[-2], : gt.shape[-1]].clamp(0.0, 1.0)
    return fg


def canonical_mvc_build_front_focus_mask(gt, alpha, flow_map, args):
    if flow_map is None:
        return None
    fg = canonical_mvc_target_foreground(gt, args).to(device=flow_map.device, dtype=flow_map.dtype)
    alpha_t = alpha.to(device=flow_map.device, dtype=flow_map.dtype).clamp(0.0, 1.0)
    k = int(getattr(args, "canonical_mvc_front_focus_prior_alpha_dilate", 0))
    if k > 1:
        alpha_t = F.max_pool2d(alpha_t.unsqueeze(0), kernel_size=k, stride=1, padding=k // 2).squeeze(0)
        alpha_t = alpha_t[..., : flow_map.shape[-2], : flow_map.shape[-1]].clamp(0.0, 1.0)
    gap = (fg - alpha_t).clamp(0.0, 1.0)
    gap_weight = float(getattr(args, "canonical_mvc_front_focus_gap_boost", 1.0))
    focus = (flow_map.clamp(0.0, 1.0) * fg * (1.0 + gap_weight * gap)).clamp(0.0, 1.0)
    floor = float(getattr(args, "canonical_mvc_front_focus_floor", 0.0))
    if floor > 0.0:
        focus = (floor + (1.0 - floor) * focus).clamp(0.0, 1.0)
    return focus


def canonical_mvc_load_front_flow_face_scores(gaussians, args):
    path = str(getattr(args, "canonical_mvc_front_flow_score_path", "") or "")
    if not path:
        return None
    if not os.path.exists(path):
        print(f"[WARN] Front flow score path does not exist: {path}")
        return None
    scores = torch.from_numpy(np.load(path)).float()
    n_faces = int(gaussians.faces.shape[0]) if getattr(gaussians, "faces", None) is not None else int(scores.numel())
    if scores.numel() != n_faces:
        print(f"[WARN] Front flow score length mismatch: got {scores.numel()}, expected {n_faces}")
        return None
    q = float(getattr(args, "canonical_mvc_front_flow_normalize_q", 0.98))
    qv = torch.quantile(scores, max(0.0, min(1.0, q))).clamp_min(1e-8)
    scores = (scores / qv).clamp(0.0, 1.0)
    power = float(getattr(args, "canonical_mvc_front_flow_power", 1.0))
    if power != 1.0:
        scores = scores.clamp_min(1e-8).pow(power)
    print(
        "[INFO] Loaded front deformation-flow scores: "
        f"path={path}, q={q:.3f}, min/mean/max="
        f"{scores.min().item():.4f}/{scores.mean().item():.4f}/{scores.max().item():.4f}"
    )
    return scores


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
