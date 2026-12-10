"""Exact frozen-state checks for first-surface optimization."""

from __future__ import annotations

from typing import Any

import torch

from emma.algorithms.morphing.surface.inputs import (
    FIXED_GLOBAL_ATTRIBUTES,
    FirstSurfaceError,
    GAUSSIAN_ATTRIBUTES,
)


def freeze_validation_state(gaussians: Any, detach_fixed_pose: Any) -> None:
    for name in GAUSSIAN_ATTRIBUTES:
        value = getattr(gaussians, name, None)
        if isinstance(value, torch.Tensor):
            value.requires_grad_(False)
    for mapping_name in ("flame_param", "flame_param_orig"):
        mapping = getattr(gaussians, mapping_name, None)
        if isinstance(mapping, dict):
            for value in mapping.values():
                if isinstance(value, torch.Tensor) and value.is_leaf:
                    value.requires_grad_(False)
    flame_model = getattr(gaussians, "flame_model", None)
    if flame_model is not None:
        flame_model.requires_grad_(False)
    detach_fixed_pose(gaussians)


def snapshot_invariant_state(gaussians: Any) -> dict[str, Any]:
    flame: dict[str, Any] = {}
    for mapping_name in ("flame_param", "flame_param_orig"):
        mapping = getattr(gaussians, mapping_name, None)
        if isinstance(mapping, dict):
            flame[mapping_name] = {
                key: value.detach().clone()
                for key, value in mapping.items()
                if isinstance(value, torch.Tensor)
            }
    return {
        "attributes": {
            name: getattr(gaussians, name).detach().clone()
            for name in GAUSSIAN_ATTRIBUTES
        },
        "binding": gaussians.binding.detach().clone(),
        "binding_counter": gaussians.binding_counter.detach().clone(),
        "flame": flame,
        "count": int(gaussians.get_xyz.shape[0]),
        "active_sh_degree": int(gaussians.active_sh_degree),
    }


def tensor_max_abs_difference(
    current: torch.Tensor, reference: torch.Tensor
) -> float:
    if current.shape != reference.shape:
        return float("inf")
    if current.numel() == 0:
        return 0.0
    return float((current.detach() - reference).abs().max().item())


def invariant_report(
    gaussians: Any,
    initial: dict[str, Any],
    selected: torch.Tensor,
    *,
    allow_selected_opacity: bool,
    max_opacity: float,
) -> dict[str, Any]:
    references = initial["attributes"]
    checks: dict[str, bool] = {}
    differences: dict[str, Any] = {}
    for name in FIXED_GLOBAL_ATTRIBUTES:
        current = getattr(gaussians, name).detach()
        reference = references[name]
        checks[f"{name}_exact"] = torch.equal(current, reference)
        differences[f"{name}_max_abs_change"] = tensor_max_abs_difference(
            current, reference
        )

    current_dc = gaussians._features_dc.detach()
    reference_dc = references["_features_dc"]
    checks["nonselected_sh0_exact"] = torch.equal(
        current_dc[~selected], reference_dc[~selected]
    )
    differences["nonselected_sh0_max_abs_change"] = tensor_max_abs_difference(
        current_dc[~selected], reference_dc[~selected]
    )

    current_opacity = gaussians._opacity.detach()
    reference_opacity = references["_opacity"]
    opacity_mask = ~selected if allow_selected_opacity else torch.ones_like(selected)
    opacity_check = (
        "nonselected_opacity_exact"
        if allow_selected_opacity
        else "phase_a_all_opacity_exact"
    )
    opacity_difference = (
        "nonselected_opacity_max_abs_change"
        if allow_selected_opacity
        else "phase_a_all_opacity_max_abs_change"
    )
    checks[opacity_check] = torch.equal(
        current_opacity[opacity_mask], reference_opacity[opacity_mask]
    )
    differences[opacity_difference] = tensor_max_abs_difference(
        current_opacity[opacity_mask], reference_opacity[opacity_mask]
    )
    if allow_selected_opacity:
        selected_raw = current_opacity[selected, 0]
        initial_raw = reference_opacity[selected, 0]
        selected_alpha = torch.sigmoid(selected_raw)
        checks["selected_opacity_raw_never_decreased"] = bool(
            (selected_raw >= initial_raw).all().item()
        )
        allowed_alpha = torch.maximum(
            torch.sigmoid(initial_raw),
            torch.full_like(initial_raw, max_opacity),
        )
        checks["selected_opacity_did_not_exceed_initial_or_0_995"] = bool(
            (selected_alpha <= allowed_alpha + 1.0e-7).all().item()
        )
        differences["selected_opacity_raw_delta_min"] = float(
            (selected_raw - initial_raw).min().item()
        )
        differences["selected_opacity_alpha_max"] = float(
            selected_alpha.max().item()
        )

    checks["binding_exact"] = torch.equal(
        gaussians.binding.detach(), initial["binding"]
    )
    checks["binding_counter_exact"] = torch.equal(
        gaussians.binding_counter.detach(), initial["binding_counter"]
    )
    differences["binding_changed"] = int(
        (gaussians.binding.detach() != initial["binding"]).sum().item()
    )
    differences["binding_counter_changed"] = int(
        (gaussians.binding_counter.detach() != initial["binding_counter"])
        .sum()
        .item()
    )
    checks["gaussian_count_exact"] = int(gaussians.get_xyz.shape[0]) == initial[
        "count"
    ]
    checks["active_sh_degree_exact"] = (
        int(gaussians.active_sh_degree) == initial["active_sh_degree"]
    )
    differences["gaussian_count_delta"] = (
        int(gaussians.get_xyz.shape[0]) - initial["count"]
    )

    flame_differences: dict[str, float] = {}
    for mapping_name, mapping in initial["flame"].items():
        current_mapping = getattr(gaussians, mapping_name, None)
        for key, reference in mapping.items():
            current = (
                current_mapping.get(key)
                if isinstance(current_mapping, dict)
                else None
            )
            check_name = f"{mapping_name}.{key}_exact"
            if not isinstance(current, torch.Tensor):
                checks[check_name] = False
                flame_differences[f"{mapping_name}.{key}"] = float("inf")
                continue
            checks[check_name] = torch.equal(current.detach(), reference)
            flame_differences[f"{mapping_name}.{key}"] = (
                tensor_max_abs_difference(current.detach(), reference)
            )
    differences["flame_max_abs_change"] = max(
        flame_differences.values(), default=0.0
    )
    differences["flame_fields"] = flame_differences
    checks["all_gaussian_attributes_finite"] = all(
        bool(torch.isfinite(getattr(gaussians, name).detach()).all().item())
        for name in GAUSSIAN_ATTRIBUTES
    )
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "differences": differences,
    }


def enforce_invariants(stage: str, report: dict[str, Any]) -> None:
    if report["passed"]:
        return
    failed = [name for name, passed in report["checks"].items() if not passed]
    raise FirstSurfaceError(
        f"{stage} exact attribute invariant violation: {failed}"
    )


__all__ = [
    "enforce_invariants",
    "freeze_validation_state",
    "invariant_report",
    "snapshot_invariant_state",
    "tensor_max_abs_difference",
]
