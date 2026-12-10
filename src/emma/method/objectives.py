"""Loss implementations and the functions that use them in the paper workflow."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class ObjectiveHook:
    objective_id: str
    component_id: str
    implementation_module: str
    implementation_function: str
    integration_module: str
    integration_function: str
    recipe_fields: tuple[str, ...]
    zero_weight_policy: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_HOOKS = (
    ObjectiveHook(
        objective_id="canonical_mesh_rgb",
        component_id="appearance_and_surface_objectives",
        implementation_module="emma.algorithms.canonical_mvc_monitor_loss",
        implementation_function="canonical_mvc_monitor_loss",
        integration_module="emma.algorithms.routecore_loop_runtime_phase",
        integration_function="multiview_loss",
        recipe_fields=(
            "routecore.mesh_rgb_weight",
            "routecore.mesh_rgb_ssim_weight",
            "routecore.mesh_rgb_gradient_weight",
        ),
        zero_weight_policy="skip preparation and return a device-local scalar zero",
    ),
    ObjectiveHook(
        objective_id="source_anchor",
        component_id="source_preservation",
        implementation_module="emma.algorithms.source_anchor",
        implementation_function="source_anchor_regularization",
        integration_module="emma.algorithms.routecore_loop_runtime_phase",
        integration_function="regularize",
        recipe_fields=(),
        zero_weight_policy="do not materialize unused anchor terms",
    ),
    ObjectiveHook(
        objective_id="human_distribution",
        component_id="animation_preservation",
        implementation_module="emma.algorithms.human_distribution",
        implementation_function="human_distribution_prior_regularization",
        integration_module="emma.algorithms.routecore_loop_runtime_phase",
        integration_function="regularize",
        recipe_fields=(
            "routecore.distribution_mode",
            "routecore.kinematic_mode",
            "routecore.xyz_residual_weight",
        ),
        zero_weight_policy="skip all prior tensor preparation when disabled",
    ),
    ObjectiveHook(
        objective_id="weighted_photometric",
        component_id="appearance_and_surface_objectives",
        implementation_module="emma.algorithms.photometric_losses",
        implementation_function="weighted_l1_loss",
        integration_module="emma.algorithms.canonical_mvc_monitor_loss",
        integration_function="canonical_mvc_monitor_loss",
        recipe_fields=("routecore.mesh_rgb_weight",),
        zero_weight_policy="return zero without raster-side diagnostics",
    ),
    ObjectiveHook(
        objective_id="first_surface_rgb",
        component_id="appearance_and_surface_objectives",
        implementation_module="emma.algorithms.first_surface_optimization",
        implementation_function="run_phase",
        integration_module="emma.pipeline.native_optimization",
        integration_function="_run_hair_and_final_pipeline",
        recipe_fields=(
            "first_surface.rgb_weight",
            "first_surface.coverage_weight",
        ),
        zero_weight_policy="phase-local loss term remains absent when its weight is zero",
    ),
)

OBJECTIVE_HOOKS: Mapping[str, ObjectiveHook] = MappingProxyType(
    {hook.objective_id: hook for hook in _HOOKS}
)


def objective_inventory() -> tuple[dict[str, object], ...]:
    return tuple(hook.to_dict() for hook in _HOOKS)


__all__ = ["OBJECTIVE_HOOKS", "ObjectiveHook", "objective_inventory"]
