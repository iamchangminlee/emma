"""Source statistics that constrain color, local position and scale."""

import math
from pathlib import Path

import numpy as np
import torch
from utils.sh_utils import SH2RGB

from emma.optimization.settings import SOURCE_PRIORS


def _weighted_mean(values, weights):
    return (weights * values).sum() / weights.sum().clamp_min(1e-6)


def _moments(values, weights):
    mean = _weighted_mean(values, weights)
    variance = _weighted_mean((values - mean).square(), weights)
    return mean, (variance + 1e-12).sqrt()


def _moment_loss(values, weights, reference):
    mean, std = _moments(values, weights)
    return (mean - reference[0]).square() + (std - reference[1]).square()


def _distance(residual):
    # Smooth the norm at zero, common when splats on one face share a color.
    eps = residual.new_tensor(1e-12)
    return (residual.square().sum(dim=-1) + eps).sqrt() - eps.sqrt()


def load_source_priors(directory, gaussians, source_count):
    """Pad original priors to the current topology. Children have no direct weight but contribute to face means."""
    count = len(gaussians._xyz)
    priors = {}
    directory = Path(directory)
    if directory.is_symlink() or not 0 < source_count <= count:
        raise ValueError(f"invalid source prior directory or Gaussian count: {directory}, {source_count}")
    for name, filename in SOURCE_PRIORS.items():
        path = directory / filename
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"missing or unsafe source prior: {path}")
        array = np.load(path, allow_pickle=False)
        shape = (3,) if name in {"log_scale_axes", "xyz_face_residual"} else ()
        if array.shape != (source_count, *shape) or not np.isfinite(array).all():
            raise ValueError(f"invalid {name} prior shape {array.shape} for {count} Gaussians")
        values = torch.as_tensor(array, dtype=torch.float32, device=gaussians._xyz.device)
        log_scale = name in {"log_scale", "log_scale_axes"}
        if not log_scale and name != "xyz_face_residual":
            values = values.clamp(0, 1)
        padded = values.new_full((count, *shape), -12.0 if log_scale else 0.0)
        padded[:source_count] = values
        priors[name] = padded
    return priors


class DistributionPrior:
    """Precompute reference moments and fixed face memberships once per pass."""

    @torch.no_grad()
    def __init__(self, gaussians, priors, routes, args):
        self.weights = torch.nan_to_num(priors["weight"], nan=0.0)
        self.enabled = bool((self.weights > 1e-8).any())
        self.binding = gaussians.binding.long()
        self.valid = self.binding >= 0
        self.faces = self.binding[self.valid]
        face_count = int(self.faces.max()) + 1 if self.faces.numel() else 0
        self.counts = self.weights.new_zeros((face_count, 1))
        self.counts.index_add_(0, self.faces, self.weights.new_ones((len(self.faces), 1)))
        self.counts.clamp_min_(1.0)

        color = torch.nan_to_num(priors["color_dev"], nan=0.0)
        self.color_cap = color * args.human_distribution_color_dev_ratio + args.human_distribution_color_dev_margin
        self.color_moments = _moments(color, self.weights)
        self.xyz_residual = torch.nan_to_num(priors["xyz_face_residual"], nan=0.0, posinf=0.0, neginf=0.0)

        opacity_edit = torch.nan_to_num(routes["opacity_edit"], nan=0.0)
        geometry = torch.nan_to_num(routes["geo_edit"], nan=0.0)
        suppress = args.human_distribution_moment_edit_suppress

        scale = torch.nan_to_num(priors["log_scale"], nan=-12.0, posinf=2.0, neginf=-20.0)
        self.scale_cap = (scale + math.log(max(args.human_distribution_scale_cap_ratio, 1e-6))
                          + args.human_distribution_scale_cap_margin)
        self.axes = torch.nan_to_num(priors["log_scale_axes"], nan=-12.0, posinf=2.0, neginf=-20.0)
        self.axis_margin = (math.log(max(args.human_distribution_scale_axis_cap_ratio, 1e-6))
                            + args.human_distribution_scale_axis_cap_margin)
        self.scale_weight = self.weights * (1.0 - suppress * torch.maximum(geometry, opacity_edit)).clamp(0, 1)
        self.scale_moments = _moments(scale, self.scale_weight)

    def face_residual(self, values):
        """Subtract the current mean of all splats bound to the same FLAME triangle."""
        sums = values.new_zeros((len(self.counts), 3))
        sums.index_add_(0, self.faces, values[self.valid])
        means = sums / self.counts
        residual = torch.zeros_like(values)
        residual[self.valid] = values[self.valid] - means[self.faces]
        return residual

    def loss(self, gaussians, args):
        if not self.enabled:
            return None
        rgb = torch.nan_to_num(SH2RGB(gaussians._features_dc[:, 0]), nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
        color = torch.nan_to_num(_distance(self.face_residual(rgb)), nan=0.0, posinf=1.0, neginf=0.0)
        offset = _distance(self.face_residual(gaussians._xyz) - self.xyz_residual)
        axes = torch.nan_to_num(gaussians._scaling, nan=-12.0, posinf=2.0, neginf=-20.0)
        scale = axes.mean(dim=1)

        color_excess = (color - self.color_cap).clamp_min(0)
        offset_excess = (offset - args.human_distribution_xyz_residual_margin).clamp_min(0)
        scale_excess = (scale - self.scale_cap).clamp_min(0)
        axis_excess = (axes - self.axes - self.axis_margin).clamp_min(0)
        axis_loss = (self.weights[:, None] * axis_excess.square()).sum() / (3.0 * self.weights.sum().clamp_min(1e-6))
        total = sum((
            args.human_distribution_color_dev_weight * _weighted_mean(color_excess.square(), self.weights),
            args.human_distribution_residual_moment_weight * _moment_loss(color, self.weights, self.color_moments),
            args.human_distribution_xyz_residual_weight * _weighted_mean(offset_excess.square(), self.weights),
            args.human_distribution_scale_cap_weight * _weighted_mean(scale_excess.square(), self.weights),
            args.human_distribution_scale_axis_cap_weight * axis_loss,
            args.human_distribution_scale_moment_weight * _moment_loss(scale, self.scale_weight, self.scale_moments),
        ))
        return total if torch.isfinite(total) else None
