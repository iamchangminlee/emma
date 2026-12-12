"""Split Gaussians in the FLAME tangent plane and initialize the new SH0 colors."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from emma.rendering.multiview import posed_view
from emma.algorithms.morphing.subdivision.select_parents import normalize_layers


class SurfaceSubdivisionError(RuntimeError):
    """Raised when a family mutation violates the frozen topology contract."""


@torch.no_grad()
def subdivide_parents_surface_tangent(
    gaussians: Any,
    selected: torch.Tensor,
    *,
    children: int,
) -> torch.Tensor:
    """Replace each parent by a square family in its bound-face tangent frame."""

    from utils.general_utils import build_rotation, inverse_sigmoid

    grid_size = int(round(math.sqrt(children)))
    if grid_size * grid_size != children or grid_size < 2:
        raise ValueError(f"children must be a square number >= 4, got {children}")
    old_count = int(gaussians._xyz.shape[0])
    parent_count = int(selected.numel())
    if parent_count == 0:
        raise SurfaceSubdivisionError(
            "no parents selected for surface-tangent subdivision"
        )

    parent_xyz = gaussians._xyz.detach()[selected]
    parent_scale = gaussians._scaling.detach()[selected].exp()
    parent_rotation = build_rotation(gaussians._rotation.detach()[selected])
    covariance = (
        parent_rotation
        @ torch.diag_embed(parent_scale.square())
        @ parent_rotation.transpose(1, 2)
    )
    tangent_covariance = covariance[:, (0, 2)][:, :, (0, 2)]
    tangent_variance, tangent_axes = torch.linalg.eigh(tangent_covariance)
    tangent_variance = tangent_variance.flip(dims=(1,)).clamp_min(1.0e-12)
    tangent_axes = tangent_axes.flip(dims=(2,))
    tangent_sigma = tangent_variance.sqrt()
    principal_sigma = torch.linalg.eigvalsh(covariance).clamp_min(1.0e-12).sqrt()

    levels = (
        torch.arange(grid_size, device=selected.device, dtype=parent_xyz.dtype)
        + 0.5
    )
    levels = (levels / grid_size - 0.5) * 2.0
    levels = levels * math.sqrt(3.0)
    coefficients = torch.cartesian_prod(levels, levels)
    scaled_coefficients = coefficients[None, :, :] * tangent_sigma[:, None, :]
    offsets_2d = torch.einsum("pij,pcj->pci", tangent_axes, scaled_coefficients)
    positions = parent_xyz[:, None, :].repeat(1, children, 1)
    positions[:, :, 0] += offsets_2d[:, :, 0]
    positions[:, :, 2] += offsets_2d[:, :, 1]

    major_axis = tangent_axes[:, :, 0]
    theta = torch.atan2(major_axis[:, 1], major_axis[:, 0])
    child_rotation = torch.zeros(
        (parent_count, 4), device=selected.device, dtype=parent_xyz.dtype
    )
    child_rotation[:, 0] = torch.cos(theta * 0.5)
    child_rotation[:, 2] = -torch.sin(theta * 0.5)
    tangent_scale = math.sqrt(3.0)
    child_tangent_sigma = tangent_sigma * tangent_scale / grid_size
    child_normal_sigma = torch.minimum(
        principal_sigma[:, 0], child_tangent_sigma.min(dim=1).values
    )
    child_scale = torch.stack(
        (
            child_tangent_sigma[:, 0],
            child_normal_sigma,
            child_tangent_sigma[:, 1],
        ),
        dim=1,
    ).clamp_min(1.0e-8)
    child_log_scale = child_scale.log()

    parent_alpha = torch.sigmoid(gaussians._opacity.detach()[selected]).clamp(
        1.0e-5, 1.0 - 1.0e-5
    )
    parent_tau = -torch.log1p(-parent_alpha)
    child_opacity = inverse_sigmoid(1.0 - torch.exp(-parent_tau / 3.0))

    gaussians._xyz.data[selected] = positions[:, 0]
    gaussians._scaling.data[selected] = child_log_scale
    gaussians._rotation.data[selected] = child_rotation
    gaussians._opacity.data[selected] = child_opacity

    # The original row holds slot zero. Append the other slots in slot-major order.
    def append_rows(parameter, rows):
        return torch.nn.Parameter(torch.cat((parameter.detach(), rows), dim=0))

    gaussians._xyz = append_rows(gaussians._xyz, positions[:, 1:].transpose(0, 1).reshape(-1, 3))
    gaussians._features_dc = append_rows(
        gaussians._features_dc, gaussians._features_dc[selected].repeat(children - 1, 1, 1)
    )
    gaussians._features_rest = append_rows(
        gaussians._features_rest, gaussians._features_rest[selected].repeat(children - 1, 1, 1)
    )
    gaussians._scaling = append_rows(gaussians._scaling, child_log_scale.repeat(children - 1, 1))
    gaussians._rotation = append_rows(gaussians._rotation, child_rotation.repeat(children - 1, 1))
    gaussians._opacity = append_rows(gaussians._opacity, child_opacity.repeat(children - 1, 1))
    new_binding = gaussians.binding.detach()[selected].repeat(children - 1)
    gaussians.binding = torch.cat((gaussians.binding.detach(), new_binding), dim=0)
    face_count = int(gaussians.face_center.shape[0])
    gaussians.binding_counter = torch.bincount(
        gaussians.binding.long(), minlength=face_count
    ).to(
        device=gaussians.binding.device,
        dtype=gaussians.binding_counter.dtype,
    )
    new_count = int(gaussians._xyz.shape[0])
    gaussians.max_radii2D = torch.zeros(new_count, device=selected.device)
    gaussians.xyz_gradient_accum = torch.zeros(
        (new_count, 1), device=selected.device
    )
    gaussians.denom = torch.zeros((new_count, 1), device=selected.device)
    if gaussians.gs_edit_filter is not None and len(gaussians.gs_edit_filter) == old_count:
        source_filter = gaussians.gs_edit_filter[
            selected.to(gaussians.gs_edit_filter.device)
        ]
        gaussians.gs_edit_filter = torch.cat(
            (gaussians.gs_edit_filter, source_filter.repeat(children - 1)), dim=0
        )
    order = torch.arange(parent_count, device=selected.device)
    family = torch.stack(
        [selected]
        + [
            old_count + child * parent_count + order
            for child in range(children - 1)
        ],
        dim=1,
    )
    return family


def family_lineage(old_count, final_count, selected, counts, families, family_flat):
    """Validate the family partition and map each new row back to its source parent."""
    if final_count != old_count + int((counts - 1).sum()):
        raise SurfaceSubdivisionError("Gaussian count does not match subdivision")
    if not np.array_equal([len(family) for family in families], counts):
        raise SurfaceSubdivisionError("family sizes do not match the assigned child counts")

    # Families are grouped by parent in this vector, but checkpoint rows are
    # appended by grid slot. Transfer the indices to the CPU only once.
    ids = family_flat.detach().cpu().numpy()
    starts = counts.cumsum() - counts
    expected = np.concatenate((selected, np.arange(old_count, final_count)))
    if not np.array_equal(np.sort(ids), np.sort(expected)):
        raise SurfaceSubdivisionError("families must cover each selected parent and appended row once")
    if not np.array_equal(ids[starts], selected):
        raise SurfaceSubdivisionError("each family must begin with its original parent")

    parents = np.arange(final_count, dtype=np.int64)
    slots = np.full(final_count, -1, dtype=np.int64)
    parents[ids] = np.repeat(selected, counts)
    slots[ids] = np.arange(len(ids)) - np.repeat(starts, counts)
    return parents, slots


@torch.no_grad()
def clamp_family_color(gaussians: Any, family_flat: torch.Tensor) -> None:
    from utils.sh_utils import RGB2SH

    lower = float(RGB2SH(torch.tensor(0.0, device=gaussians._features_dc.device)))
    upper = float(RGB2SH(torch.tensor(1.0, device=gaussians._features_dc.device)))
    gaussians._features_dc.data[family_flat] = (
        gaussians._features_dc.detach()[family_flat].clamp(lower, upper)
    )


@torch.no_grad()
def initialize_family_sh0(
    gaussians: Any,
    child_ids: torch.Tensor,
    records: list[dict[str, Any]],
    timestep: int,
    pipeline: Any,
    background: torch.Tensor,
    min_layer_weight: float,
) -> None:
    """Initialize family DC color from target pixels owned after subdivision."""

    from gaussian_renderer import render
    from utils.sh_utils import RGB2SH

    clamp_family_color(gaussians, child_ids)
    count = int(child_ids.numel())
    total_count = int(gaussians._xyz.shape[0])
    lookup = torch.full(
        (total_count,), -1, device=child_ids.device, dtype=torch.long
    )
    lookup[child_ids] = torch.arange(count, device=child_ids.device)
    mass = torch.zeros(count, device=child_ids.device)
    target_sum = torch.zeros((count, 3), device=child_ids.device)

    for record in records:
        with posed_view(gaussians, timestep, record["pose"]):
            package = render(record["view"], gaussians, pipeline, background)
        ids = normalize_layers(package["gs_render_id"]).long()
        weights = normalize_layers(package["gs_render_alphaT"]).float().clamp_min(0)
        for layer in range(int(ids.shape[0])):
            layer_ids = ids[layer]
            valid_id = (layer_ids >= 0) & (layer_ids < total_count)
            local_ids = torch.full_like(layer_ids, -1)
            local_ids[valid_id] = lookup[layer_ids[valid_id]]
            valid = (
                record["valid"]
                & (local_ids >= 0)
                & (weights[layer] >= min_layer_weight)
            )
            if not bool(valid.any()):
                continue
            index = local_ids[valid]
            contribution = weights[layer][valid]
            target = record["target"][:, valid].T
            mass.scatter_add_(0, index, contribution)
            target_sum.index_add_(0, index, target * contribution[:, None])

    observed = mass > 0
    target_mean = target_sum / mass[:, None].clamp_min(1.0e-8)
    gaussians._features_dc.data[child_ids[observed], 0, :] = RGB2SH(
        target_mean[observed].clamp(0, 1)
    )
