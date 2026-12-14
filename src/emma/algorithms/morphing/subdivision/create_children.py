"""Allocate children from projected radius, deformation and opacity on the bound face."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from emma.optimization.settings import VariableChildRecipe
from emma.algorithms.morphing.routes.materialize import load_scalar_map

from emma.algorithms.morphing.subdivision.surface import (
    family_lineage,
    initialize_family_sh0,
    subdivide_parents_surface_tangent,
)


class ChildBirthError(RuntimeError):
    """Raised when child allocation or topology publication is invalid."""


def allocate_child_counts(
    *,
    selected: np.ndarray,
    mean_radius: np.ndarray,
    deformation: np.ndarray,
    binding: np.ndarray,
    alpha: np.ndarray,
    face_count: int,
    parameters: VariableChildRecipe,
) -> np.ndarray:
    """Assign exactly one of 1/4/16/64 children to each selected parent."""

    for limits in (
        (parameters.deformation_4, parameters.deformation_16, parameters.deformation_64),
        (parameters.capacity_need_4, parameters.capacity_need_16, parameters.capacity_need_64),
    ):
        if not (0 <= limits[0] <= limits[1] <= limits[2] and math.isfinite(limits[2])):
            raise ValueError("child thresholds must be finite, nonnegative and nondecreasing")
    if not math.isfinite(parameters.capacity_floor) or parameters.capacity_floor <= 0:
        raise ValueError("capacity_floor must be finite and positive")
    face_alpha_capacity = np.bincount(
        binding, weights=alpha, minlength=face_count
    ).astype(np.float64, copy=False)
    selected_capacity = face_alpha_capacity[binding[selected]]
    selected_radius = mean_radius[selected].astype(np.float64, copy=False)
    selected_deformation = deformation[selected].astype(np.float64, copy=False)
    if not (
        np.isfinite(selected_capacity).all()
        and np.isfinite(selected_radius).all()
        and np.isfinite(selected_deformation).all()
    ):
        raise ChildBirthError("selected neutral allocation inputs must be finite")

    capacity_need = (
        selected_deformation
        * selected_radius
        / np.sqrt(np.maximum(selected_capacity, parameters.capacity_floor))
    )
    counts = np.ones(selected.size, dtype=np.int64)
    counts[
        (selected_deformation >= parameters.deformation_4)
        & (capacity_need >= parameters.capacity_need_4)
    ] = 4
    counts[
        (selected_deformation >= parameters.deformation_16)
        & (capacity_need >= parameters.capacity_need_16)
    ] = 16
    counts[
        (selected_deformation >= parameters.deformation_64)
        & (capacity_need >= parameters.capacity_need_64)
    ] = 64
    return counts


def materialize_families(
    gaussians: Any,
    selected: torch.Tensor,
    child_counts: torch.Tensor,
) -> list[torch.Tensor]:
    families: list[torch.Tensor | None] = [None] * int(selected.numel())
    for count_tensor in torch.unique(child_counts, sorted=True):
        count = int(count_tensor.item())
        positions = torch.nonzero(
            child_counts == count, as_tuple=False
        ).squeeze(-1)
        bucket_parents = selected[positions]
        if count == 1:
            bucket_families = bucket_parents[:, None]
        else:
            bucket_families = subdivide_parents_surface_tangent(
                gaussians,
                bucket_parents,
                children=count,
            )
        for bucket_row, selected_position in enumerate(positions.tolist()):
            families[selected_position] = bucket_families[bucket_row]
    if any(family is None for family in families):
        raise ChildBirthError(
            "a selected parent is missing its materialized family"
        )
    return [family for family in families if family is not None]


@torch.no_grad()
def subdivide_avatar(
    gaussians, records, timestep, background, *,
    selected_np: np.ndarray, mean_radius: np.ndarray, deformation_path: Path,
    policy: VariableChildRecipe, output_dir: Path, checkpoint_path: Path,
) -> None:
    """Split selected parents, initialize their colors and verify FLAME binding."""

    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    device = gaussians._xyz.device
    old_count = int(gaussians._xyz.shape[0])
    if selected_np.size != np.unique(selected_np).size:
        raise ChildBirthError("selected parents must be unique")
    if (
        selected_np.size == 0
        or selected_np.min() < 0
        or selected_np.max() >= old_count
    ):
        raise ChildBirthError(f"selected parents must lie in [0,{old_count})")
    selected = torch.from_numpy(selected_np).to(device=device, dtype=torch.long)

    deformation = load_scalar_map(deformation_path, old_count)
    if mean_radius.shape != (old_count,) or not np.isfinite(mean_radius).all():
        raise ChildBirthError("projected radii must be finite and match the warmup topology")

    binding_np = (
        gaussians.binding.detach().cpu().numpy().astype(np.int64, copy=False)
    )
    alpha_np = (
        torch.sigmoid(gaussians._opacity.detach()[:, 0])
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    face_count = int(gaussians.face_center.shape[0])
    counts_np = allocate_child_counts(
        selected=selected_np,
        mean_radius=mean_radius,
        deformation=deformation,
        binding=binding_np,
        alpha=alpha_np,
        face_count=face_count,
        parameters=policy,
    )
    child_counts = torch.from_numpy(counts_np).to(
        device=device, dtype=torch.long
    )

    families = materialize_families(
        gaussians, selected, child_counts
    )
    final_count = int(gaussians._xyz.shape[0])
    family_flat = torch.cat(families)
    route_parent = family_lineage(
        old_count, final_count, selected_np, counts_np, families, family_flat
    )
    if not np.array_equal(gaussians.binding.detach().cpu().numpy(), binding_np[route_parent]):
        raise ChildBirthError("a Gaussian no longer shares its parent's FLAME binding")
    initialize_family_sh0(
        gaussians,
        family_flat,
        records,
        timestep,
        background,
        policy.min_layer_weight,
    )

    np.save(output_dir / "parent_lineage.npy", route_parent, allow_pickle=False)

    gaussians.select_mesh_by_timestep(timestep)
    for name in ("face_center", "face_scaling", "face_orien_mat", "face_orien_quat"):
        value = getattr(gaussians, name, None)
        if value is not None:
            setattr(gaussians, name, value.detach())
    torch.save((gaussians.capture(), policy.checkpoint_iteration), checkpoint_path)
