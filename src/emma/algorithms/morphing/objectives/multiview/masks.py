"""Load the masks and select the views used by multiview supervision."""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F


def canonical_mvc_masked_mean(value, mask, eps=1e-8):
    mask = mask.to(device=value.device, dtype=value.dtype)
    return (value * mask).sum() / mask.sum().clamp_min(eps)


def canonical_mvc_alpha_edge_map(alpha):
    alpha = alpha.clamp(0.0, 1.0)
    dx = F.pad(torch.abs(alpha[..., :, 1:] - alpha[..., :, :-1]), (0, 1, 0, 0))
    dy = F.pad(torch.abs(alpha[..., 1:, :] - alpha[..., :-1, :]), (0, 0, 0, 1))
    return (dx + dy).clamp(0.0, 1.0)


def canonical_mvc_mesh_outside_weight(mesh_alpha, alpha_cur, args):
    if mesh_alpha is None or alpha_cur is None:
        return None, None
    mesh_alpha = mesh_alpha.detach().clamp(0.0, 1.0)
    alpha_ref = alpha_cur.detach().clamp(0.0, 1.0)
    outside = (alpha_ref - mesh_alpha).clamp(0.0, 1.0)
    if outside.sum().item() <= 0:
        return None, outside

    outside_space = (1.0 - mesh_alpha).clamp(0.0, 1.0)
    outside_power = float(getattr(args, "canonical_mvc_mesh_outside_power", 1.0))
    if outside_power != 1.0:
        outside_space = outside_space.clamp_min(1e-8).pow(outside_power)

    band = torch.ones_like(mesh_alpha)
    band_k = int(getattr(args, "canonical_mvc_mesh_outside_band_dilate", 0))
    if band_k > 1:
        if band_k % 2 == 0:
            band_k += 1
        dilated = F.max_pool2d(mesh_alpha.unsqueeze(0), kernel_size=band_k, stride=1, padding=band_k // 2).squeeze(0)
        band = (dilated - mesh_alpha).clamp(0.0, 1.0)
        band_floor = float(getattr(args, "canonical_mvc_mesh_outside_band_floor", 0.0))
        if band_floor > 0.0:
            band = (band + band_floor * dilated.clamp(0.0, 1.0)).clamp(0.0, 1.0)

    alpha_power = float(getattr(args, "canonical_mvc_mesh_outside_alpha_power", 1.0))
    weight = outside
    if alpha_power != 1.0:
        weight = weight.clamp_min(1e-8).pow(alpha_power)
    weight = weight * outside_space * band

    smooth_k = int(getattr(args, "canonical_mvc_mesh_outside_smooth", 0))
    if smooth_k > 1:
        if smooth_k % 2 == 0:
            smooth_k += 1
        weight = F.avg_pool2d(weight.unsqueeze(0), kernel_size=smooth_k, stride=1, padding=smooth_k // 2).squeeze(0)
        weight = weight[..., : mesh_alpha.shape[-2], : mesh_alpha.shape[-1]].clamp(0.0, 1.0)
    floor = float(getattr(args, "canonical_mvc_mesh_outside_mask_floor", 0.0))
    if floor > 0.0:
        positive = (weight > 1e-6).to(dtype=weight.dtype)
        weight = (weight + floor * positive).clamp(0.0, 1.0)
    return weight.clamp(0.0, 1.0), outside


def canonical_mvc_load_gaussian_mask_scores(path, gaussians, label, pad_value=1.0):
    path = str(path or "")
    if not path:
        return None
    if not os.path.exists(path):
        print(f"[WARN] {label} path does not exist: {path}")
        return None
    scores = torch.from_numpy(np.load(path)).float().flatten()
    n_gauss = int(gaussians.get_xyz.shape[0])
    if scores.numel() != n_gauss:
        raise RuntimeError(
            f"{label} cardinality mismatch: {path} has N={scores.numel()}, expected N={n_gauss}; production masks are never padded or truncated"
        )
    scores = scores.clamp(0.0, 1.0)
    print(
        f"[INFO] Loaded {label}: path={path}, values={scores.numel()}, "
        f"mean={scores.mean().item():.4f}, max={scores.max().item():.4f}"
    )
    return scores


def canonical_mvc_target_tensor(target, key, ref, mode="bilinear"):
    value = target.get(key, None)
    if value is None:
        return None
    value = value.to(device=ref.device, dtype=ref.dtype)
    if value.shape[-2:] != ref.shape[-2:]:
        value = F.interpolate(
            value.unsqueeze(0),
            size=ref.shape[-2:],
            mode=mode,
            align_corners=False if mode == "bilinear" else None,
        ).squeeze(0)
    return value


def canonical_mvc_lowpass(image, kernel):
    kernel = int(kernel)
    if kernel <= 1:
        return image
    if kernel % 2 == 0:
        kernel += 1
    return F.avg_pool2d(image[None], kernel_size=kernel, stride=1, padding=kernel // 2)[0]


def canonical_mvc_sample_gaussian_scalar_from_render_ids(pkg, scalar_map, ref):
    if scalar_map is None or pkg is None or "gs_render_id" not in pkg:
        return None
    ids = pkg["gs_render_id"]
    ids = torch.nan_to_num(ids.float(), nan=-1.0).long()
    while ids.dim() > 2:
        ids = ids[0]
    if ids.shape[-2:] != ref.shape[-2:]:
        ids = (
            F.interpolate(
                ids[None, None].float(),
                size=ref.shape[-2:],
                mode="nearest",
            )
            .squeeze(0)
            .squeeze(0)
            .long()
        )
    n = int(scalar_map.shape[0])
    valid = (ids >= 0) & (ids < n)
    sampled = torch.zeros_like(ref[:1], dtype=ref.dtype, device=ref.device)
    if valid.any():
        sampled[0, valid] = scalar_map.to(device=ref.device, dtype=ref.dtype)[ids[valid]]
    return sampled.clamp(0.0, 1.0)


def parse_index_set(text):
    if text is None:
        return None
    text = str(text).strip()
    if not text:
        return None

    out = set()
    for chunk in text.replace(";", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            a, b = chunk.split("-", 1)
            a, b = int(a), int(b)
            lo, hi = min(a, b), max(a, b)
            out.update(range(lo, hi + 1))
        else:
            out.add(int(chunk))
    return out


def canonical_mvc_token_list(text):
    tokens = []
    for chunk in str(text or "").replace(";", ",").split(","):
        chunk = chunk.strip()
        if chunk:
            tokens.append(chunk.lower())
    return tokens


def canonical_mvc_is_front(view_index, item_name, args):
    index_set = parse_index_set(getattr(args, "canonical_mvc_front_indices", ""))
    if index_set is not None and int(view_index) in index_set:
        return True
    name = str(item_name or "").lower()
    for token in canonical_mvc_token_list(getattr(args, "canonical_mvc_front_name_tokens", "front")):
        if token in name:
            return True
    return False
