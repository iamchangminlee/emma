"""Suppress Gaussian components disconnected from the target mesh silhouette."""

import cv2
import numpy as np
import torch

from emma.external.gaussian_avatar import gaussian_avatar_module

inverse_sigmoid = gaussian_avatar_module("utils.general_utils").inverse_sigmoid


def disconnected_opacity_due(args, iteration):
    interval = args.disconnected_opacity_interval
    return interval > 0 and iteration >= args.disconnected_opacity_start and iteration % interval == 0


@torch.no_grad()
def accumulate_disconnected_mass(pkg, mesh_alpha, mass, args):
    """Sum pixel contributions from components that never touch the mesh."""
    if "gs_render_id" not in pkg or "gs_render_alphaT" not in pkg:
        return
    ids = torch.nan_to_num(pkg["gs_render_id"].detach().float(), nan=-1.0).long()
    weights = pkg["gs_render_alphaT"].detach().float().clamp_min(0.0)
    while ids.dim() > 3:
        ids, weights = ids[0], weights[0]
    if ids.dim() == 2:
        ids, weights = ids.unsqueeze(0), weights.unsqueeze(0)
    layers = args.disconnected_layers
    ids, weights = ids[:layers], weights[:layers]
    valid = (
        (ids >= 0)
        & (ids < mass.numel())
        & (weights >= args.disconnected_min_weight)
    )
    foreground = weights.sum(dim=0).clamp(0.0, 1.0) >= args.disconnected_alpha_threshold
    _, labels = cv2.connectedComponents(foreground.cpu().numpy().astype(np.uint8), connectivity=8)
    inside = mesh_alpha.squeeze(0) >= args.disconnected_mesh_threshold
    supported = np.unique(labels[inside.cpu().numpy() & (labels > 0)])
    disconnected = (labels > 0) & ~np.isin(labels, supported)
    selected = valid & torch.from_numpy(disconnected).to(device=mass.device).unsqueeze(0)
    if selected.any():
        mass.scatter_add_(0, ids[selected], weights[selected])


@torch.no_grad()
def cap_disconnected_opacity(gaussians, mass, gates, args):
    """Cap unsupported splats after Adam and clear their opacity moments."""
    selected = (mass >= args.disconnected_mass_floor) & (gates["src_pres"].to(mass) <= args.disconnected_preservation_max)
    indices = torch.nonzero(selected, as_tuple=False).squeeze(-1)
    if indices.numel() == 0:
        return
    opacity = gaussians._opacity
    cap = float(np.clip(args.disconnected_opacity_cap, 1e-5, 1.0 - 1e-5))
    alpha = torch.sigmoid(opacity[indices, 0])
    capped = torch.minimum(alpha, torch.full_like(alpha, cap)).clamp(1e-6, 1.0 - 1e-6)
    opacity[indices, 0] = inverse_sigmoid(capped)
    state = gaussians.optimizer.state.get(opacity, {})
    for key in ("exp_avg", "exp_avg_sq"):
        if key in state:
            state[key][indices] = 0
