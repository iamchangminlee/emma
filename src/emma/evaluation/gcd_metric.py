"""Native numerical core for Gaussian Chamfer Distance evaluation."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree


def weighted_min_dist(
    query: torch.Tensor,
    ref: torch.Tensor,
    weights: torch.Tensor,
    chunk_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    total = torch.zeros((), dtype=torch.float64, device=device)
    wsum = torch.zeros((), dtype=torch.float64, device=device)
    ref_d = ref.to(device=device, dtype=torch.float32)
    for start in range(0, query.shape[0], chunk_size):
        end = min(start + chunk_size, query.shape[0])
        q = query[start:end].to(device=device, dtype=torch.float32)
        w = weights[start:end].to(device=device, dtype=torch.float64)
        d = torch.cdist(q, ref_d).min(dim=1).values.to(torch.float64)
        total += (w * d).sum()
        wsum += w.sum()
    return total, wsum


def weighted_min_dist_kdtree(
    query: torch.Tensor,
    ref: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    query_np = query.detach().cpu().numpy().astype(np.float32, copy=False)
    ref_np = ref.detach().cpu().numpy().astype(np.float32, copy=False)
    weights_np = weights.detach().cpu().numpy().astype(np.float64, copy=False)
    dists, _idx = cKDTree(ref_np).query(query_np, k=1, workers=-1)
    dists = np.asarray(dists, dtype=np.float64)
    return (
        torch.tensor(float(np.sum(weights_np * dists)), dtype=torch.float64),
        torch.tensor(float(np.sum(weights_np)), dtype=torch.float64),
    )


def compute_gcd(
    source_xyz: torch.Tensor,
    source_w: torch.Tensor,
    edited_xyz: torch.Tensor,
    edited_w: torch.Tensor,
    chunk_size: int,
    device: torch.device,
    backend: str = "kdtree",
    eps: float = 1e-8,
) -> dict[str, float]:
    d_head = torch.linalg.norm(source_xyz.max(dim=0).values - source_xyz.min(dim=0).values)
    d_head = torch.clamp(d_head, min=eps)

    if backend == "kdtree":
        s_total, s_wsum = weighted_min_dist_kdtree(source_xyz, edited_xyz, source_w)
        e_total, e_wsum = weighted_min_dist_kdtree(edited_xyz, source_xyz, edited_w)
    elif backend == "torch":
        s_total, s_wsum = weighted_min_dist(source_xyz, edited_xyz, source_w, chunk_size, device)
        e_total, e_wsum = weighted_min_dist(edited_xyz, source_xyz, edited_w, chunk_size, device)
    else:
        raise ValueError(f"unknown GCD backend: {backend}")
    term_s = s_total / torch.clamp(s_wsum, min=eps)
    term_e = e_total / torch.clamp(e_wsum, min=eps)
    gcd = (term_s + term_e) / d_head.to(dtype=torch.float64)
    return {
        "gcd": float(gcd.cpu()),
        "source_to_edited": float(term_s.cpu()),
        "edited_to_source": float(term_e.cpu()),
        "d_head": float(d_head.cpu()),
    }


__all__ = ["compute_gcd", "weighted_min_dist", "weighted_min_dist_kdtree"]
