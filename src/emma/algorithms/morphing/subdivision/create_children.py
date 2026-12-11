"""Materialize the approved neutral-only paper variable child families.

The selected parent set is an input and never changes here.  Capacity is
allocated only from neutral projected radius, source-to-target deformation,
and opacity mass on the parent's bound surface face.  No semantic label or
animation frame participates in the policy.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from emma.rendering.multiview import load_views

from emma.algorithms.morphing.subdivision.select_parents import (
    _camera_id,
    _posed_view,
    _render_target_mesh,
    erode_foreground,
)
from emma.algorithms.morphing.subdivision.surface import (
    build_adaptive_route_sidecars,
    initialize_family_sh0,
    subdivide_parents_surface_tangent,
)


class ChildBirthError(RuntimeError):
    """Raised when child allocation or topology publication is invalid."""


@dataclass(frozen=True)
class ChildCapacityParameters:
    """Frozen neutral-only variable-capacity policy."""

    deformation_4: float = 0.30
    deformation_16: float = 0.50
    deformation_64: float = 0.70
    capacity_need_4: float = 0.50
    capacity_need_16: float = 1.25
    capacity_need_64: float = 2.25
    capacity_floor: float = 1.0e-3

    def validate(self) -> None:
        if not (
            0.0 <= self.deformation_4
            <= self.deformation_16
            <= self.deformation_64
        ):
            raise ValueError(
                "deformation thresholds must be finite and nondecreasing"
            )
        if not (
            0.0 <= self.capacity_need_4
            <= self.capacity_need_16
            <= self.capacity_need_64
        ):
            raise ValueError(
                "capacity-need thresholds must be finite and nondecreasing"
            )
        if not math.isfinite(self.capacity_floor) or self.capacity_floor <= 0:
            raise ValueError("capacity_floor must be finite and positive")


def load_vector(path: Path, label: str, *, dtype: np.dtype) -> np.ndarray:
    values = np.asarray(np.load(path, allow_pickle=False), dtype=dtype).reshape(-1)
    if values.ndim != 1:
        raise ChildBirthError(f"{label} must be a vector: {path}")
    return values


def allocate_child_counts(
    *,
    selected: np.ndarray,
    mean_radius: np.ndarray,
    deformation: np.ndarray,
    binding: np.ndarray,
    alpha: np.ndarray,
    face_count: int,
    parameters: ChildCapacityParameters,
) -> np.ndarray:
    """Assign exactly one of 1/4/16/64 children to each selected parent."""

    parameters.validate()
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
    if not np.isin(counts, np.asarray([1, 4, 16, 64], dtype=np.int64)).all():
        raise ChildBirthError("child-count policy emitted an unsupported cardinality")
    return counts


def materialize_families(
    gaussians: Any,
    selected: torch.Tensor,
    child_counts: torch.Tensor,
) -> tuple[list[torch.Tensor], list[dict[str, object]]]:
    families: list[torch.Tensor | None] = [None] * int(selected.numel())
    buckets: list[dict[str, object]] = []
    for count_tensor in torch.unique(child_counts, sorted=True):
        count = int(count_tensor.item())
        positions = torch.nonzero(
            child_counts == count, as_tuple=False
        ).squeeze(-1)
        bucket_parents = selected[positions]
        if count == 1:
            bucket_families = bucket_parents[:, None]
        else:
            bucket_families, _ = subdivide_parents_surface_tangent(
                gaussians,
                bucket_parents,
                children=count,
                moment_preserving=False,
                mixture_preserving=True,
            )
        for bucket_row, selected_position in enumerate(positions.tolist()):
            families[selected_position] = bucket_families[bucket_row]
        buckets.append(
            {
                "children_per_parent": count,
                "parents": int(positions.numel()),
                "selected_positions": positions.detach().cpu().tolist(),
            }
        )
    if any(family is None for family in families):
        raise ChildBirthError(
            "a selected parent is missing its materialized family"
        )
    return [family for family in families if family is not None], buckets


def tensor_max_abs_change(before: torch.Tensor, after: torch.Tensor) -> float:
    if before.numel() == 0:
        return 0.0
    return float((before - after).abs().max().item())


def _parameters(arguments: argparse.Namespace) -> ChildCapacityParameters:
    return ChildCapacityParameters(
        deformation_4=arguments.deformation_4,
        deformation_16=arguments.deformation_16,
        deformation_64=arguments.deformation_64,
        capacity_need_4=arguments.capacity_need_4,
        capacity_need_16=arguments.capacity_need_16,
        capacity_need_64=arguments.capacity_need_64,
        capacity_floor=arguments.capacity_floor,
    )


def _validate_family_geometry(
    original, gaussians, old_count, nonselected, nonselected_changes, original_binding,
    child_counts, selected,
):
    for name, before in original.items():
        after = getattr(gaussians, name).detach()[:old_count]
        change = tensor_max_abs_change(before[nonselected], after[nonselected])
        nonselected_changes[name] = change
        if not torch.equal(before[nonselected], after[nonselected]):
            raise ChildBirthError(
                f"nonselected prefix changed in {name}: {change}"
            )
    binding_changes = int(
        (
            original_binding[nonselected]
            != gaussians.binding[:old_count][nonselected]
        )
        .sum()
        .item()
    )
    nonselected_changes["binding_changed"] = binding_changes
    if binding_changes:
        raise ChildBirthError(
            f"nonselected prefix binding changed at {binding_changes} rows"
        )

    one_positions = torch.nonzero(
        child_counts == 1, as_tuple=False
    ).squeeze(-1)
    one_parents = selected[one_positions]
    k1_geometry_changes = {
        name: tensor_max_abs_change(
            original[name][one_parents],
            getattr(gaussians, name)[:old_count][one_parents],
        )
        for name in ("_xyz", "_scaling", "_rotation", "_opacity")
    }
    if any(value != 0.0 for value in k1_geometry_changes.values()):
        raise ChildBirthError(
            "K=1 family geometry/opacity was not an exact no-op: "
            f"{k1_geometry_changes}"
        )
    return k1_geometry_changes


@torch.no_grad()
def build_child_birth(arguments: argparse.Namespace) -> None:
    """Execute the frozen paper birth operation and publish its artifacts."""

    from local_renderer import Renderer as TexturedMeshRenderer
    from optimization_full_gs_confidence_canonical_mvc import (
        canonical_mvc_load_textured_obj,
        render_gaussian_alpha_map,
    )

    output_dir = Path(arguments.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_path = Path(arguments.save_checkpoint).resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    gaussians, multiview_items, selected_timestep = load_views(arguments)
    device = gaussians._xyz.device
    old_count = int(gaussians._xyz.shape[0])

    selected_path = Path(arguments.selected_parents)
    selected_np = load_vector(
        selected_path, "selected parents", dtype=np.int64
    )
    if selected_np.size != np.unique(selected_np).size:
        raise ChildBirthError("selected parents must be unique")
    if (
        selected_np.size == 0
        or selected_np.min() < 0
        or selected_np.max() >= old_count
    ):
        raise ChildBirthError(f"selected parents must lie in [0,{old_count})")
    selected = torch.from_numpy(selected_np).to(device=device, dtype=torch.long)

    mean_radius = load_vector(arguments.mean_radius, "mean radius", dtype=np.float32)
    deformation_path = Path(arguments.deformation_route)
    deformation = load_vector(
        deformation_path, "deformation route", dtype=np.float32
    )
    if mean_radius.size != old_count or deformation.size != old_count:
        raise ChildBirthError(
            "allocation inputs must match the warmup topology: "
            f"radius={mean_radius.size}, deformation={deformation.size}, "
            f"warmup={old_count}"
        )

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
    parameters = _parameters(arguments)
    counts_np = allocate_child_counts(
        selected=selected_np,
        mean_radius=mean_radius,
        deformation=deformation,
        binding=binding_np,
        alpha=alpha_np,
        face_count=face_count,
        parameters=parameters,
    )
    child_counts = torch.from_numpy(counts_np).to(
        device=device, dtype=torch.long
    )

    textured_mesh = canonical_mvc_load_textured_obj(
        str(arguments.textured_mesh_obj), device=device
    )
    textured_mesh.auto_normal()
    mesh_renderer = TexturedMeshRenderer()
    pipeline = SimpleNamespace(
        debug=False, compute_cov3D_python=False, convert_SHs_python=False
    )
    background = torch.ones(3, device=device)
    records: list[dict[str, Any]] = []
    for view_index, (name, camera, _ground_truth, pose, _confidence) in enumerate(
        multiview_items
    ):
        camera_number = (
            arguments.front_id
            if name.startswith("extra_front_")
            else _camera_id(name, view_index)
        )
        with _posed_view(gaussians, selected_timestep, pose):
            current_alpha = (
                render_gaussian_alpha_map(gaussians, camera, pipeline)
                .detach()
                .float()
                .clamp(0, 1)
            )
            target, target_alpha, _face_id = _render_target_mesh(
                mesh_renderer, textured_mesh, gaussians, camera
            )
        valid = erode_foreground(
            (target_alpha[0] >= arguments.mesh_fg_threshold)
            & (current_alpha[0] >= arguments.current_alpha_threshold),
            arguments.boundary_margin,
        )
        records.append(
            {
                "camera": int(camera_number),
                "view": camera,
                "pose": pose,
                "target": target.detach(),
                "valid": valid,
            }
        )

    tracked_names = (
        "_xyz",
        "_features_dc",
        "_features_rest",
        "_scaling",
        "_rotation",
        "_opacity",
    )
    original = {
        name: getattr(gaussians, name).detach().clone()
        for name in tracked_names
    }
    original_binding = gaussians.binding.detach().clone()

    families, _ = materialize_families(
        gaussians, selected, child_counts
    )
    final_count = int(gaussians._xyz.shape[0])
    route_parent, route_slot, _ = build_adaptive_route_sidecars(
        old_count=old_count,
        final_count=final_count,
        selected=selected,
        child_counts=child_counts,
        families=families,
    )
    family_flat = torch.cat(families)
    initialize_family_sh0(
        gaussians,
        family_flat,
        "rendered-target",
        records,
        selected_timestep,
        pipeline,
        background,
        arguments.min_layer_weight,
    )

    selected_mask = torch.zeros(old_count, device=device, dtype=torch.bool)
    selected_mask[selected] = True
    nonselected = ~selected_mask
    nonselected_changes: dict[str, float | int] = {}
    _validate_family_geometry(
        original, gaussians, old_count, nonselected, nonselected_changes, original_binding,
        child_counts, selected,
    )

    # The source prefix keeps its original indices. Each new child inherits
    # its parent's identity and its position in that parent's family.
    np.save(output_dir / "child_counts_per_parent.npy", counts_np, allow_pickle=False)
    np.save(output_dir / "parent_lineage.npy", route_parent, allow_pickle=False)
    np.save(output_dir / "lineage_slot.npy", route_slot, allow_pickle=False)

    expected_count = old_count + int(np.sum(counts_np - 1, dtype=np.int64))
    if final_count != expected_count:
        raise ChildBirthError(f"topology equation failed: {final_count} != {expected_count}")
    gaussians.select_mesh_by_timestep(arguments.ga_timestep)
    for name in ("face_center", "face_scaling", "face_orien_mat", "face_orien_quat"):
        value = getattr(gaussians, name, None)
        if value is not None:
            setattr(gaussians, name, value.detach())
    torch.save((gaussians.capture(), arguments.checkpoint_iteration), checkpoint_path)
