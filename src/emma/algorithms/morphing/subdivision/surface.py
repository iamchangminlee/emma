"""Surface-tangent Gaussian family construction for Full V11 child birth.

This module owns only topology mutation, lineage construction, and family SH0
initialization.  Capacity allocation and artifact publication live in
``emma.algorithms.morphing.subdivision.create_children`` so both pieces can be tested independently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from emma.algorithms.morphing.subdivision.select_parents import (
    _posed_view,
    metric_quantiles,
    normalize_layers,
)


class SurfaceSubdivisionError(RuntimeError):
    """Raised when a family mutation violates the frozen topology contract."""


@torch.no_grad()
def subdivide_parents_surface_tangent(
    gaussians: Any,
    selected: torch.Tensor,
    *,
    children: int,
    moment_preserving: bool = False,
    mixture_preserving: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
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

    parent_xyz = gaussians._xyz.detach()[selected].clone()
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
    if mixture_preserving or moment_preserving:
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
    tangent_scale = math.sqrt(3.0) if mixture_preserving else 1.0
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
    if mixture_preserving:
        parent_tau = -torch.log1p(-parent_alpha)
        child_opacity = inverse_sigmoid(1.0 - torch.exp(-parent_tau / 3.0))
    else:
        child_opacity = inverse_sigmoid(parent_alpha)

    gaussians._xyz.data[selected] = positions[:, 0]
    gaussians._scaling.data[selected] = child_log_scale
    gaussians._rotation.data[selected] = child_rotation
    gaussians._opacity.data[selected] = child_opacity

    def repeat_selected(value: torch.Tensor) -> torch.Tensor:
        source = value.detach()[selected].clone()
        return source.repeat((children - 1,) + (1,) * (source.ndim - 1))

    gaussians._xyz = torch.nn.Parameter(
        torch.cat(
            (
                gaussians._xyz.detach(),
                positions[:, 1:].transpose(0, 1).reshape(-1, 3),
            ),
            dim=0,
        )
    )
    gaussians._features_dc = torch.nn.Parameter(
        torch.cat(
            (
                gaussians._features_dc.detach(),
                repeat_selected(gaussians._features_dc),
            ),
            dim=0,
        )
    )
    gaussians._features_rest = torch.nn.Parameter(
        torch.cat(
            (
                gaussians._features_rest.detach(),
                repeat_selected(gaussians._features_rest),
            ),
            dim=0,
        )
    )
    gaussians._scaling = torch.nn.Parameter(
        torch.cat(
            (
                gaussians._scaling.detach(),
                child_log_scale.repeat(children - 1, 1),
            ),
            dim=0,
        )
    )
    gaussians._rotation = torch.nn.Parameter(
        torch.cat(
            (
                gaussians._rotation.detach(),
                child_rotation.repeat(children - 1, 1),
            ),
            dim=0,
        )
    )
    gaussians._opacity = torch.nn.Parameter(
        torch.cat(
            (
                gaussians._opacity.detach(),
                child_opacity.repeat(children - 1, 1),
            ),
            dim=0,
        )
    )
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
    return family, parent_alpha.squeeze(-1)


def build_adaptive_route_sidecars(
    *,
    old_count: int,
    final_count: int,
    selected: torch.Tensor,
    child_counts: torch.Tensor,
    families: list[torch.Tensor],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Build and verify exact lineage for ragged replacement families."""

    selected_np = selected.detach().cpu().numpy().astype(np.int64)
    child_counts_np = child_counts.detach().cpu().numpy().astype(np.int64)
    expected_output = int(old_count + np.sum(child_counts_np - 1, dtype=np.int64))
    if final_count != expected_output:
        raise SurfaceSubdivisionError(
            "adaptive topology equation failed: "
            f"final={final_count}, old={old_count}, "
            f"sum(children-1)={int(np.sum(child_counts_np - 1, dtype=np.int64))}"
        )
    if len(families) != int(selected_np.size):
        raise SurfaceSubdivisionError(
            f"adaptive family count {len(families)} does not match selected "
            f"parents {selected_np.size}"
        )

    route_parent_indices = np.arange(final_count, dtype=np.int64)
    route_lineage_slot = np.full(final_count, -1, dtype=np.int64)
    family_id_arrays: list[np.ndarray] = []
    for selected_position, (parent, expected_children, family) in enumerate(
        zip(selected_np, child_counts_np, families, strict=True)
    ):
        family_ids = family.detach().cpu().numpy().astype(np.int64).reshape(-1)
        if family_ids.size != int(expected_children):
            raise SurfaceSubdivisionError(
                f"adaptive family {selected_position} has {family_ids.size} IDs, "
                f"expected {expected_children}"
            )
        if family_ids.size == 0 or family_ids[0] != parent:
            raise SurfaceSubdivisionError(
                f"adaptive family {selected_position} does not begin with parent {parent}"
            )
        if family_ids.min() < 0 or family_ids.max() >= final_count:
            raise SurfaceSubdivisionError(
                f"adaptive family {selected_position} references IDs outside "
                f"[0,{final_count})"
            )
        family_id_arrays.append(family_ids)
        route_parent_indices[family_ids] = parent
        route_lineage_slot[family_ids] = np.arange(family_ids.size, dtype=np.int64)

    family_ids_flat = np.concatenate(family_id_arrays)
    unique_family_ids = np.unique(family_ids_flat)
    if unique_family_ids.size != family_ids_flat.size:
        raise SurfaceSubdivisionError(
            "adaptive replacement produced duplicate family Gaussian IDs"
        )
    expected_family_ids = np.concatenate(
        (selected_np, np.arange(old_count, final_count, dtype=np.int64))
    )
    if not np.array_equal(np.sort(unique_family_ids), np.sort(expected_family_ids)):
        raise SurfaceSubdivisionError(
            "adaptive family tensors must contain exactly the selected prefix "
            "parents and every appended Gaussian"
        )
    if not np.array_equal(
        route_parent_indices[:old_count], np.arange(old_count, dtype=np.int64)
    ):
        raise SurfaceSubdivisionError(
            "adaptive replacement violated warmup-prefix parent identity"
        )
    selected_prefix = np.zeros(old_count, dtype=bool)
    selected_prefix[selected_np] = True
    if not np.array_equal(
        route_lineage_slot[:old_count][selected_prefix],
        np.zeros(int(selected_prefix.sum()), dtype=np.int64),
    ):
        raise SurfaceSubdivisionError(
            "adaptive selected parents must occupy lineage slot zero"
        )
    if not np.array_equal(
        route_lineage_slot[:old_count][~selected_prefix],
        np.full(int((~selected_prefix).sum()), -1, dtype=np.int64),
    ):
        raise SurfaceSubdivisionError(
            "adaptive replacement changed a nonselected prefix lineage slot"
        )
    for family_ids in family_id_arrays:
        observed_slots = route_lineage_slot[family_ids]
        expected_slots = np.arange(family_ids.size, dtype=np.int64)
        if not np.array_equal(observed_slots, expected_slots):
            raise SurfaceSubdivisionError(
                "adaptive family slots are not contiguous from zero"
            )

    appended_count = int(final_count - old_count)
    equation = (
        f"{final_count} = {old_count} + sum(child_counts_per_parent - 1) "
        f"= {expected_output}"
    )
    return route_parent_indices, route_lineage_slot, {
        "prefix_identity_verified": True,
        "nonselected_prefix_unchanged": True,
        "slots_contiguous_verified": True,
        "family_ids_unique_verified": True,
        "appended_gaussians": appended_count,
        "topology_equation": equation,
    }


@torch.no_grad()
def clamp_family_color(gaussians: Any, family_flat: torch.Tensor) -> None:
    from utils.sh_utils import RGB2SH

    lower = float(RGB2SH(torch.tensor(0.0, device=gaussians._features_dc.device)))
    upper = float(RGB2SH(torch.tensor(1.0, device=gaussians._features_dc.device)))
    gaussians._features_dc.data[family_flat] = (
        gaussians._features_dc.detach()[family_flat].clamp(lower, upper)
    )


@torch.no_grad()
def initialize_child_sh0_from_rendered_target(
    gaussians: Any,
    child_ids: torch.Tensor,
    records: list[dict[str, Any]],
    timestep: int,
    pipeline: Any,
    background: torch.Tensor,
    min_layer_weight: float,
) -> dict[str, object]:
    """Initialize family DC color from target pixels owned after subdivision."""

    from gaussian_renderer import render
    from utils.sh_utils import RGB2SH

    count = int(child_ids.numel())
    total_count = int(gaussians._xyz.shape[0])
    lookup = torch.full(
        (total_count,), -1, device=child_ids.device, dtype=torch.long
    )
    lookup[child_ids] = torch.arange(count, device=child_ids.device)
    mass = torch.zeros(count, device=child_ids.device)
    target_sum = torch.zeros((count, 3), device=child_ids.device)
    target_sq_sum = torch.zeros((count, 3), device=child_ids.device)

    for record in records:
        with _posed_view(gaussians, timestep, record["pose"]):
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
            target_sq_sum.index_add_(
                0, index, target.square() * contribution[:, None]
            )

    observed = mass > 0
    target_mean = target_sum / mass[:, None].clamp_min(1.0e-8)
    target_variance = (
        target_sq_sum / mass[:, None].clamp_min(1.0e-8) - target_mean.square()
    ).clamp_min(0)
    target_std = target_variance.sqrt().mean(dim=1)
    gaussians._features_dc.data[child_ids[observed], 0, :] = RGB2SH(
        target_mean[observed].clamp(0, 1)
    )
    return {
        "enabled": True,
        "observed_children": int(observed.sum().item()),
        "observed_fraction": float(observed.float().mean().item()),
        "mass": metric_quantiles(mass, observed),
        "target_rgb_std": metric_quantiles(target_std, observed),
    }


@torch.no_grad()
def initialize_family_sh0(
    gaussians: Any,
    family_ids: torch.Tensor,
    mode: str,
    records: list[dict[str, Any]],
    timestep: int,
    pipeline: Any,
    background: torch.Tensor,
    min_layer_weight: float,
) -> dict[str, object]:
    from utils.sh_utils import SH2RGB

    before_rgb = SH2RGB(gaussians._features_dc.detach()[family_ids, 0, :])
    before_invalid = (before_rgb < 0) | (before_rgb > 1)
    result: dict[str, object] = {
        "enabled": mode != "parent",
        "mode": mode,
        "family_gaussians": int(family_ids.numel()),
        "invalid_channels_before": int(before_invalid.sum().item()),
        "invalid_gaussians_before": int(before_invalid.any(dim=1).sum().item()),
    }
    if mode == "parent":
        return result

    clamp_family_color(gaussians, family_ids)
    if mode == "rendered-target":
        result["rendered_target"] = initialize_child_sh0_from_rendered_target(
            gaussians,
            family_ids,
            records,
            timestep,
            pipeline,
            background,
            min_layer_weight,
        )

    after_rgb = SH2RGB(gaussians._features_dc.detach()[family_ids, 0, :])
    after_invalid = (after_rgb < 0) | (after_rgb > 1)
    result.update(
        {
            "invalid_channels_after": int(after_invalid.sum().item()),
            "invalid_gaussians_after": int(after_invalid.any(dim=1).sum().item()),
        }
    )
    return result


class TopologyLineageError(RuntimeError):
    """Raised when checkpoint topology or persistent prefixes do not match."""


_PERSISTENT_PREFIX_FIELDS = {
    1: "xyz",
    2: "features_dc",
    3: "features_rest",
    4: "scaling",
    5: "rotation",
    6: "opacity",
    7: "binding",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_capture(payload: object) -> object:
    return payload[0] if isinstance(payload, tuple) and len(payload) == 2 else payload


def _gaussian_count(payload: object, path: Path) -> int:
    capture = _checkpoint_capture(payload)
    if not isinstance(capture, (tuple, list)) or len(capture) < 2:
        raise TopologyLineageError(
            f"Unsupported Gaussian checkpoint payload: {path}"
        )
    xyz = capture[1]
    if (
        not hasattr(xyz, "shape")
        or len(xyz.shape) != 2
        or int(xyz.shape[1]) != 3
    ):
        raise TopologyLineageError(
            f"Checkpoint does not contain captured XYZ at index 1: {path}"
        )
    return int(xyz.shape[0])


def derive_topology_lineage(
    *,
    source_checkpoint: Path,
    checkpoint: Path,
    lineage_path: Path,
    manifest_path: Path,
    require_identity: bool = False,
) -> dict[str, Any]:
    """Verify a preserved source prefix and write its explicit lineage."""

    source_checkpoint = source_checkpoint.resolve()
    checkpoint = checkpoint.resolve()
    lineage_path = lineage_path.resolve()
    manifest_path = manifest_path.resolve()
    source_payload = torch.load(
        source_checkpoint, map_location="cpu", weights_only=False
    )
    output_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source_count = _gaussian_count(source_payload, source_checkpoint)
    output_count = _gaussian_count(output_payload, checkpoint)
    if require_identity and output_count != source_count:
        raise TopologyLineageError(
            f"Identity topology mismatch: source N={source_count}, "
            f"output N={output_count}"
        )
    if not require_identity and output_count < source_count:
        raise TopologyLineageError(
            f"Support birth topology mismatch: source N={source_count}, "
            f"output N={output_count}"
        )
    support_count = output_count - source_count

    source_capture = _checkpoint_capture(source_payload)
    output_capture = _checkpoint_capture(output_payload)
    if not isinstance(source_capture, (tuple, list)) or not isinstance(
        output_capture, (tuple, list)
    ):
        raise TopologyLineageError(
            "Unsupported checkpoint payload for support lineage verification"
        )
    if len(output_capture) < len(source_capture):
        raise TopologyLineageError(
            "Output checkpoint capture is shorter than source capture"
        )

    verified_prefix_fields: list[int] = []
    for index, field_name in _PERSISTENT_PREFIX_FIELDS.items():
        if index >= len(source_capture) or index >= len(output_capture):
            raise TopologyLineageError(
                "Checkpoint capture is missing persistent Gaussian field "
                f"{field_name} at index {index}"
            )
        source_value = source_capture[index]
        output_value = output_capture[index]
        if (
            not torch.is_tensor(source_value)
            or not torch.is_tensor(output_value)
            or source_value.ndim == 0
            or output_value.ndim != source_value.ndim
            or int(source_value.shape[0]) != source_count
            or int(output_value.shape[0]) != output_count
            or tuple(output_value.shape[1:]) != tuple(source_value.shape[1:])
        ):
            raise TopologyLineageError(
                f"Support birth changed {field_name} layout at capture index "
                f"{index}: source={getattr(source_value, 'shape', None)}, "
                f"output={getattr(output_value, 'shape', None)}"
            )
        if not torch.equal(source_value, output_value[:source_count]):
            raise TopologyLineageError(
                f"Support birth reordered or modified source {field_name} "
                f"at capture index {index}"
            )
        verified_prefix_fields.append(index)

    lineage = np.concatenate(
        (
            np.arange(source_count, dtype=np.int64),
            np.full(support_count, -1, dtype=np.int64),
        )
    )
    lineage_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(lineage_path, lineage, allow_pickle=False)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "operation": "identity" if require_identity else "append_support",
        "identity_required": bool(require_identity),
        "source_checkpoint": str(source_checkpoint),
        "source_checkpoint_sha256": _sha256_file(source_checkpoint),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256_file(checkpoint),
        "source_gaussians": source_count,
        "support_gaussians": support_count,
        "output_gaussians": output_count,
        "topology_equation": (
            f"{output_count} = {source_count} + {support_count}"
        ),
        "order": (
            "source identity"
            if require_identity
            else "source-prefix identity, then support birth"
        ),
        "source_prefix_identity_verified": True,
        "verified_prefix_tensor_indices": verified_prefix_fields,
        "verified_prefix_fields": [
            _PERSISTENT_PREFIX_FIELDS[index]
            for index in verified_prefix_fields
        ],
        "verified_prefix_tensor_count": len(verified_prefix_fields),
        "lineage": str(lineage_path),
        "lineage_sha256": _sha256_file(lineage_path),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--require-identity", action="store_true")
    arguments = parser.parse_args(argv)
    manifest = derive_topology_lineage(
        source_checkpoint=arguments.source_checkpoint,
        checkpoint=arguments.checkpoint,
        lineage_path=arguments.lineage,
        manifest_path=arguments.manifest,
        require_identity=arguments.require_identity,
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
