"""Materialize the approved neutral-only Full V11 variable child families.

The selected parent set is an input and never changes here.  Capacity is
allocated only from neutral projected radius, source-to-target deformation,
and opacity mass on the parent's bound surface face.  No semantic label or
animation frame participates in the policy.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from PIL import Image

from emma.algorithms.morphing.subdivision.select_parents import (
    _camera_id,
    _load_gaussian_model,
    _posed_view,
    _render_target_mesh,
    erode_foreground,
    normalize_layers,
)
from emma.algorithms.morphing.subdivision.surface import (
    build_adaptive_route_sidecars,
    initialize_family_sh0,
    subdivide_parents_surface_tangent,
)


class ChildBirthError(RuntimeError):
    """Raised when child allocation or topology publication is invalid."""


COUNT_COLORS = {
    1: (50, 110, 255),
    4: (20, 210, 200),
    16: (255, 170, 20),
    64: (235, 30, 210),
}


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, object]:
    resolved = path.resolve()
    values = np.load(resolved, mmap_mode="r", allow_pickle=False)
    return {
        "path": str(resolved),
        "sha256": sha256_file(resolved),
        "shape": [int(value) for value in values.shape],
        "dtype": str(values.dtype),
    }


def load_vector(path: Path, label: str, *, dtype: np.dtype) -> np.ndarray:
    values = np.asarray(np.load(path, allow_pickle=False), dtype=dtype).reshape(-1)
    if values.ndim != 1:
        raise ChildBirthError(f"{label} must be a vector: {path}")
    return values


def distribution(values: np.ndarray) -> dict[str, int]:
    unique, counts = np.unique(values, return_counts=True)
    return {
        str(int(value)): int(count)
        for value, count in zip(unique, counts, strict=True)
    }


def quantiles(values: np.ndarray) -> dict[str, float]:
    result = np.quantile(
        values.astype(np.float64), [0.0, 0.25, 0.5, 0.75, 1.0]
    )
    return {
        name: float(value)
        for name, value in zip(
            ("min", "q25", "median", "q75", "max"), result, strict=True
        )
    }


def allocate_child_counts(
    *,
    selected: np.ndarray,
    mean_radius: np.ndarray,
    deformation: np.ndarray,
    binding: np.ndarray,
    alpha: np.ndarray,
    face_count: int,
    parameters: ChildCapacityParameters,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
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
    return counts, {
        "selected_mean_radius": selected_radius.astype(np.float32),
        "selected_deformation": selected_deformation.astype(np.float32),
        "selected_face_alpha_capacity": selected_capacity.astype(np.float32),
        "selected_capacity_need": capacity_need.astype(np.float32),
        "face_alpha_capacity": face_alpha_capacity.astype(np.float32),
    }


@torch.no_grad()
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


def _to_pil(image: torch.Tensor) -> Image.Image:
    array = (
        image.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    )
    return Image.fromarray((array * 255.0 + 0.5).astype(np.uint8), mode="RGB")


def save_allocation_image(
    *,
    base: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    row_child_count: torch.Tensor,
    output: Path,
) -> dict[str, int]:
    layers = normalize_layers(ids).long()
    layer_weights = normalize_layers(weights).float().clamp_min(0)
    best_layer = layer_weights.argmax(dim=0, keepdim=True)
    top_ids = layers.gather(0, best_layer).squeeze(0)
    valid = (top_ids >= 0) & (top_ids < row_child_count.numel())
    safe_ids = top_ids.clamp(0, row_child_count.numel() - 1)
    pixel_count = torch.where(
        valid, row_child_count[safe_ids], torch.zeros_like(top_ids)
    )

    rgb = (
        (base.detach().float().clamp(0, 1) * 255.0)
        .byte()
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    overlay = rgb.astype(np.float32)
    visible: dict[str, int] = {}
    for count, color in COUNT_COLORS.items():
        mask = pixel_count.eq(count).cpu().numpy()
        visible[str(count)] = int(mask.sum())
        overlay[mask] = (
            overlay[mask] * 0.25
            + np.asarray(color, dtype=np.float32) * 0.75
        )
    Image.fromarray(
        np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB"
    ).save(output)
    return visible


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


def _load_views(arguments, output_dir, build_ga_scene_multiview_items):
    load_arguments = SimpleNamespace(
        checkpoint=str(arguments.checkpoint),
        source_path=str(arguments.source_path),
        out_dir=str(output_dir),
        vhap_param=str(arguments.vhap_param),
        vhap_template_mesh="",
        flame_motion_source_dir="",
        flame_motion_fields="",
        ga_mv_camera_ids=arguments.camera_ids,
        ga_mv_timestep=arguments.ga_timestep,
        ga_mv_front_camera_ids=(
            "" if arguments.front_camera_json else str(arguments.front_id)
        ),
        ga_mv_front_gt_path=str(arguments.front_image),
        ga_mv_extra_front_camera_json=str(arguments.front_camera_json),
        ga_mv_front_motion_npz=str(arguments.front_motion_npz),
        ga_mv_front_motion_fields=arguments.front_motion_fields,
        ga_mv_side_motion_npz=str(arguments.side_motion_npz),
        ga_mv_side_motion_fields=arguments.side_motion_fields,
        white_background=True,
    )
    model_arguments = argparse.Namespace(
        checkpoint=str(arguments.checkpoint),
        source_path=str(arguments.source_path),
        output_dir=str(output_dir),
        vhap_param=str(arguments.vhap_param),
    )
    gaussians, scene = _load_gaussian_model(model_arguments)
    gaussians.select_mesh_by_timestep(arguments.ga_timestep)
    multiview_items, selected_timestep = build_ga_scene_multiview_items(
        scene, load_arguments
    )
    return gaussians, multiview_items, selected_timestep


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


def _save_lineage(arguments, old_count, route_parent, output_dir, route_slot):
    if arguments.warmup_root_lineage is None:
        warmup_root = np.arange(old_count, dtype=np.int64)
    else:
        warmup_root = load_vector(
            Path(arguments.warmup_root_lineage),
            "warmup root lineage",
            dtype=np.int64,
        )
        if warmup_root.size != old_count:
            raise ChildBirthError(
                "warmup root lineage does not match the warmup checkpoint"
            )
    root_lineage = warmup_root[route_parent]
    np.save(
        output_dir / "parent_lineage.npy", route_parent, allow_pickle=False
    )
    np.save(output_dir / "root_lineage.npy", root_lineage, allow_pickle=False)
    np.save(output_dir / "lineage_slot.npy", route_slot, allow_pickle=False)


def _write_topology(
    output_dir, summary, selected_np, counts_np, parameters, old_count, final_count,
    route_checks, k64_policy_exact,
):
    topology_manifest_path = output_dir / "topology_manifest.json"
    topology_manifest = {
        "schema_version": 1,
        "operation": "variable_child_capacity_v11_ragged_replace",
        "warmup_checkpoint": summary["inputs"]["warmup_checkpoint"],
        "warmup_checkpoint_sha256": summary["inputs"][
            "warmup_checkpoint_sha256"
        ],
        "checkpoint": summary["birth"]["saved_checkpoint"],
        "checkpoint_sha256": summary["birth"]["saved_checkpoint_sha256"],
        "selected_parents": file_record(
            output_dir / "selected_parent_indices.npy"
        ),
        "child_counts_per_parent": file_record(
            output_dir / "child_counts_per_parent.npy"
        ),
        "parent_lineage": file_record(output_dir / "parent_lineage.npy"),
        "root_lineage": file_record(output_dir / "root_lineage.npy"),
        "lineage_slot": file_record(output_dir / "lineage_slot.npy"),
        "family_offsets": file_record(output_dir / "family_offsets.npy"),
        "family_indices": file_record(output_dir / "family_indices.npy"),
        "selected_parent_count": int(selected_np.size),
        "child_count_distribution": distribution(counts_np),
        "allowed_child_counts": [1, 4, 16, 64],
        "deformation_thresholds": summary["allocation"][
            "deformation_thresholds"
        ],
        "capacity_need_thresholds": summary["allocation"][
            "capacity_need_thresholds"
        ],
        "capacity_floor": parameters.capacity_floor,
        "warmup_gaussians": old_count,
        "output_gaussians": final_count,
        "appended_gaussians": int(
            np.sum(counts_np - 1, dtype=np.int64)
        ),
        "topology_equation": summary["topology"]["topology_equation"],
        "verification": {
            "prefix_identity": route_checks["prefix_identity_verified"],
            "nonselected_prefix_unchanged": route_checks[
                "nonselected_prefix_unchanged"
            ],
            "slots_contiguous": route_checks["slots_contiguous_verified"],
            "family_ids_unique": route_checks["family_ids_unique_verified"],
            "k64_policy_exact": k64_policy_exact,
        },
    }
    topology_manifest_path.write_text(
        json.dumps(topology_manifest, indent=2) + "\n", encoding="utf-8"
    )
    summary["topology"]["manifest"] = str(topology_manifest_path.resolve())
    summary["topology"]["manifest_sha256"] = sha256_file(
        topology_manifest_path
    )


@torch.no_grad()
def build_child_birth(arguments: argparse.Namespace) -> dict[str, Any]:
    """Execute the frozen Full V11 birth operation and publish its artifacts."""

    from gaussian_renderer import render
    from local_renderer import Renderer as TexturedMeshRenderer
    from optimization_full_gs_confidence_canonical_mvc import (
        build_ga_scene_multiview_items,
        canonical_mvc_load_textured_obj,
        render_gaussian_alpha_map,
    )

    output_dir = Path(arguments.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_path = Path(arguments.save_checkpoint).resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    gaussians, multiview_items, selected_timestep = _load_views(
        arguments, output_dir, build_ga_scene_multiview_items,
    )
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

    contributor_path = Path(arguments.contributor_metrics)
    with np.load(contributor_path, allow_pickle=False) as metrics:
        if "mean_radius" not in metrics:
            raise ChildBirthError("contributor metrics lack mean_radius")
        mean_radius = np.asarray(
            metrics["mean_radius"], dtype=np.float32
        ).reshape(-1)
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
    counts_np, allocation_arrays = allocate_child_counts(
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
            package = render(camera, gaussians, pipeline, background)
            base = package["render"].detach().float().clamp(0, 1)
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
                "base": base,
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

    families, buckets = materialize_families(
        gaussians, selected, child_counts
    )
    final_count = int(gaussians._xyz.shape[0])
    route_parent, route_slot, route_checks = build_adaptive_route_sidecars(
        old_count=old_count,
        final_count=final_count,
        selected=selected,
        child_counts=child_counts,
        families=families,
    )
    family_flat = torch.cat(families)
    sh0_summary = initialize_family_sh0(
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
    k1_geometry_changes = _validate_family_geometry(
        original, gaussians, old_count, nonselected, nonselected_changes, original_binding,
        child_counts, selected,
    )

    np.save(
        output_dir / "selected_parent_indices.npy",
        selected_np,
        allow_pickle=False,
    )
    np.save(
        output_dir / "child_counts_per_parent.npy",
        counts_np,
        allow_pickle=False,
    )
    np.save(
        output_dir / "route_parent_indices.npy",
        route_parent,
        allow_pickle=False,
    )
    np.save(
        output_dir / "route_lineage_slot.npy", route_slot, allow_pickle=False
    )
    family_offsets = np.zeros(selected_np.size + 1, dtype=np.int64)
    family_offsets[1:] = np.cumsum(counts_np, dtype=np.int64)
    np.save(output_dir / "family_offsets.npy", family_offsets, allow_pickle=False)
    np.save(
        output_dir / "family_indices.npy",
        family_flat.detach().cpu().numpy().astype(np.int64),
        allow_pickle=False,
    )
    np.savez_compressed(
        output_dir / "allocation_metrics.npz",
        selected_parent_indices=selected_np,
        child_counts_per_parent=counts_np,
        **allocation_arrays,
    )

    _save_lineage(arguments, old_count, route_parent, output_dir, route_slot)

    gaussians.select_mesh_by_timestep(arguments.ga_timestep)
    for name in ("face_center", "face_scaling", "face_orien_mat", "face_orien_quat"):
        value = getattr(gaussians, name, None)
        if value is not None:
            setattr(gaussians, name, value.detach())
    torch.save(
        (gaussians.capture(), arguments.checkpoint_iteration), checkpoint_path
    )

    row_child_count_np = np.zeros(final_count, dtype=np.int64)
    selected_count_lookup = np.zeros(old_count, dtype=np.int64)
    selected_count_lookup[selected_np] = counts_np
    row_child_count_np[:] = selected_count_lookup[route_parent]
    row_child_count = torch.from_numpy(row_child_count_np).to(device=device)
    diagnostic_dir = output_dir / "allocation_views"
    per_view_pixels: dict[str, dict[str, int]] = {}
    if not arguments.skip_diagnostic_io:
        diagnostic_dir.mkdir(parents=True, exist_ok=True)
        for record in records:
            with _posed_view(gaussians, selected_timestep, record["pose"]):
                package = render(
                    record["view"], gaussians, pipeline, background
                )
            camera_number = int(record["camera"])
            _to_pil(package["render"].detach().clamp(0, 1)).save(
                diagnostic_dir / f"cam_{camera_number:02d}_birth.png"
            )
            _to_pil(record["target"]).save(
                diagnostic_dir / f"cam_{camera_number:02d}_target.png"
            )
            per_view_pixels[str(camera_number)] = save_allocation_image(
                base=package["render"],
                ids=package["gs_render_id"],
                weights=package["gs_render_alphaT"],
                row_child_count=row_child_count,
                output=(
                    diagnostic_dir
                    / f"cam_{camera_number:02d}_allocation.png"
                ),
            )

    expected_final = int(
        old_count + np.sum(counts_np - 1, dtype=np.int64)
    )
    if final_count != expected_final:
        raise ChildBirthError(
            f"topology equation failed: {final_count} != {expected_final}"
        )
    high_deformation = (
        allocation_arrays["selected_deformation"]
        >= parameters.deformation_64
    )
    high_deformation_k64_exact = bool(
        np.array_equal(high_deformation, counts_np == 64)
    )
    k64_policy = high_deformation & (
        allocation_arrays["selected_capacity_need"]
        >= parameters.capacity_need_64
    )
    k64_policy_exact = bool(np.array_equal(k64_policy, counts_np == 64))
    summary: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "neutral_variable_child_capacity_v11",
        "contract": {
            "neutral_only": True,
            "animation_supervision": False,
            "semantic_gate": False,
            "parent_selection_changed": False,
            "parent_selection_source": str(selected_path.resolve()),
            "only_experimental_variable": "children_per_selected_parent",
        },
        "inputs": {
            "warmup_checkpoint": str(Path(arguments.checkpoint).resolve()),
            "warmup_checkpoint_sha256": sha256_file(
                Path(arguments.checkpoint)
            ),
            "selected_parents": str(selected_path.resolve()),
            "selected_parents_sha256": sha256_file(selected_path),
            "contributor_metrics": str(contributor_path.resolve()),
            "contributor_metrics_sha256": sha256_file(contributor_path),
            "deformation_route": str(deformation_path.resolve()),
            "deformation_route_sha256": sha256_file(deformation_path),
        },
        "allocation": {
            "allowed_child_counts": [1, 4, 16, 64],
            "formula": (
                "capacity_need = source_to_target_deformation * "
                "neutral_mean_projected_radius_px / "
                "sqrt(sum(sigmoid(opacity)) on the parent bound surface face); "
                "nested deformation/capacity_need thresholds assign 1,4,16,64"
            ),
            "semantic_inputs": [],
            "animation_inputs": [],
            "deformation_thresholds": {
                "4": parameters.deformation_4,
                "16": parameters.deformation_16,
                "64": parameters.deformation_64,
            },
            "capacity_need_thresholds": {
                "4": parameters.capacity_need_4,
                "16": parameters.capacity_need_16,
                "64": parameters.capacity_need_64,
            },
            "capacity_floor": parameters.capacity_floor,
            "child_count_distribution": distribution(counts_np),
            "selected_parent_count": int(selected_np.size),
            "family_gaussians": int(counts_np.sum(dtype=np.int64)),
            "appended_gaussians": int(
                np.sum(counts_np - 1, dtype=np.int64)
            ),
            "selected_deformation": quantiles(
                allocation_arrays["selected_deformation"]
            ),
            "selected_face_alpha_capacity": quantiles(
                allocation_arrays["selected_face_alpha_capacity"]
            ),
            "selected_capacity_need": quantiles(
                allocation_arrays["selected_capacity_need"]
            ),
            "high_deformation_k64_exact": high_deformation_k64_exact,
            "k64_policy_exact": k64_policy_exact,
            "bucket_calls": buckets,
        },
        "topology": {
            "warmup_gaussians": old_count,
            "output_gaussians": final_count,
            "topology_equation": (
                f"{final_count} = {old_count} + "
                "sum(child_counts_per_parent - 1)"
            ),
            "route_parent_indices": str(
                (output_dir / "route_parent_indices.npy").resolve()
            ),
            "route_lineage_slot": str(
                (output_dir / "route_lineage_slot.npy").resolve()
            ),
            "parent_lineage": str(
                (output_dir / "parent_lineage.npy").resolve()
            ),
            "root_lineage": str(
                (output_dir / "root_lineage.npy").resolve()
            ),
            "lineage_slot": str(
                (output_dir / "lineage_slot.npy").resolve()
            ),
            **route_checks,
        },
        "birth": {
            "subdivision_operation": "replace",
            "subdivision_frame": "surface-tangent",
            "surface_mixture_preserving": True,
            "family_sh0_initialization": "rendered-target",
            "position_optimization": False,
            "scale_optimization": False,
            "k1_geometry_opacity_exact_noop": k1_geometry_changes,
            "nonselected_prefix_max_abs_change": nonselected_changes,
            "child_target_initialization": sh0_summary,
            "saved_checkpoint": str(checkpoint_path),
            "saved_checkpoint_sha256": sha256_file(checkpoint_path),
        },
        "diagnostics": {
            "skipped": bool(arguments.skip_diagnostic_io),
            "allocation_colors_rgb": {
                str(key): list(value) for key, value in COUNT_COLORS.items()
            },
            "visible_top_owner_pixels_per_view": per_view_pixels,
            "directory": (
                ""
                if arguments.skip_diagnostic_io
                else str(diagnostic_dir.resolve())
            ),
        },
    }
    if not k64_policy_exact:
        raise ChildBirthError(
            "the materialized K=64 set does not match the V11 policy"
        )

    _write_topology(
        output_dir, summary, selected_np, counts_np, parameters, old_count, final_count,
        route_checks, k64_policy_exact,
    )
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-path", type=Path, required=True)
    parser.add_argument("--vhap-param", type=Path, required=True)
    parser.add_argument("--front-image", type=Path, required=True)
    parser.add_argument("--textured-mesh-obj", type=Path, required=True)
    parser.add_argument("--selected-parents", type=Path, required=True)
    parser.add_argument("--contributor-metrics", type=Path, required=True)
    parser.add_argument("--deformation-route", type=Path, required=True)
    parser.add_argument("--warmup-root-lineage", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--save-checkpoint", type=Path, required=True)
    parser.add_argument("--camera-ids", default="0-15")
    parser.add_argument("--front-id", type=int, default=16)
    parser.add_argument("--front-camera-json", default="")
    parser.add_argument("--front-motion-npz", default="")
    parser.add_argument(
        "--front-motion-fields",
        default="translation,rotation,neck_pose,jaw_pose,eyes_pose,expr",
    )
    parser.add_argument("--side-motion-npz", default="")
    parser.add_argument(
        "--side-motion-fields",
        default="translation,rotation,neck_pose,jaw_pose,eyes_pose,expr",
    )
    parser.add_argument("--ga-timestep", type=int, default=0)
    parser.add_argument("--checkpoint-iteration", type=int, default=400)
    parser.add_argument("--deformation-4", type=float, default=0.30)
    parser.add_argument("--deformation-16", type=float, default=0.50)
    parser.add_argument("--deformation-64", type=float, default=0.70)
    parser.add_argument("--capacity-need-4", type=float, default=0.50)
    parser.add_argument("--capacity-need-16", type=float, default=1.25)
    parser.add_argument("--capacity-need-64", type=float, default=2.25)
    parser.add_argument("--capacity-floor", type=float, default=1.0e-3)
    parser.add_argument("--mesh-fg-threshold", type=float, default=0.50)
    parser.add_argument("--current-alpha-threshold", type=float, default=0.80)
    parser.add_argument("--boundary-margin", type=int, default=4)
    parser.add_argument("--min-layer-weight", type=float, default=0.002)
    parser.add_argument(
        "--skip-diagnostic-io",
        action="store_true",
        help=(
            "Skip post-birth allocation PNGs; checkpoint construction is unchanged."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    summary = build_child_birth(arguments)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ChildBirthError",
    "ChildCapacityParameters",
    "allocate_child_counts",
    "build_child_birth",
    "build_parser",
    "main",
    "materialize_families",
]
