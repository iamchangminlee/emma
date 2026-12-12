"""Anchor local Gaussian positions and rotations to the start of a fitting pass."""

from typing import NamedTuple

import torch


class SourceAnchor(NamedTuple):
    start_xyz: torch.Tensor
    start_rotation: torch.Tensor
    weight: torch.Tensor


@torch.no_grad()
def prepare_source_anchor(gaussians, args, preservation, geometry) -> SourceAnchor:
    floor = float(args.source_anchor_edit_floor)
    ceiling = float(args.source_anchor_edit_ceil)
    geometry = geometry.to(gaussians._xyz).clamp(0.0, 1.0)
    if ceiling > floor:
        edit = ((geometry - floor) / max(ceiling - floor, 1e-8)).clamp(0.0, 1.0)
    else:
        edit = (geometry >= floor).to(geometry.dtype)

    minimum = float(args.source_anchor_min_preserve)
    preserve = minimum + (1.0 - minimum) * (1.0 - edit)
    geo_minimum = float(args.source_anchor_geo_min_preserve)
    weight = geo_minimum + preservation.to(preserve).clamp(0.0, 1.0) * (preserve - geo_minimum)
    return SourceAnchor(gaussians._xyz.detach().clone(), gaussians._rotation.detach().clone(), weight)


def source_anchor_regularization(gaussians, anchor: SourceAnchor, args):
    losses = []
    for current, reference, threshold, strength in (
        (gaussians._xyz, anchor.start_xyz, args.source_anchor_xyz_threshold, args.source_anchor_lambda_xyz),
        (gaussians._rotation, anchor.start_rotation, args.source_anchor_rotation_threshold, args.source_anchor_lambda_rotation),
    ):
        if strength > 0.0:
            threshold = max(float(threshold), 1e-8)
            deviation = (current - reference).pow(2).sum(dim=-1) / (threshold * threshold)
            losses.append(float(strength) * (anchor.weight * deviation.to(anchor.weight)).mean())
    return sum(losses) if losses else None
