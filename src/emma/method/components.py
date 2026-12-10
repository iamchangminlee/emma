"""Paper components and implementation entry points for emma run --plan."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class MethodComponent:
    """Where one paper component is configured and implemented."""

    component_id: str
    paper_role: str
    implementation_modules: tuple[str, ...]
    primary_functions: tuple[str, ...]
    recipe_fields: tuple[str, ...]
    change_guide: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_COMPONENTS = (
    MethodComponent(
        component_id="target_mesh_refinement",
        paper_role="Fit and use the stylized supporting surface.",
        implementation_modules=(
            "emma.preprocessing.workflow",
            "emma.algorithms.preblend",
            "emma.optimization.scientific",
            "emma.optimization.environment",
        ),
        primary_functions=(
            "run_target_preprocess",
            "build_preblend",
            "preblend",
            "build_optimization_environment",
        ),
        recipe_fields=(
            "preblend",
            "preblend_transport_floor",
            "preblend_src_pres_max",
        ),
        change_guide="Follow the fitted target mesh into preblend and compare source_mesh_retained.",
    ),
    MethodComponent(
        component_id="editability_maps",
        paper_role="Materialize per-Gaussian geometry, appearance, and preservation routes.",
        implementation_modules=(
            "emma.pipeline.native_map",
            "emma.algorithms.route_materializer",
            "emma.algorithms.map_route_refinement_stage",
            "emma.algorithms.route_controls",
        ),
        primary_functions=(
            "run_native_map",
            "materialize_route_overrides",
            "main",
            "build_route_controls",
        ),
        recipe_fields=(),
        change_guide="Trace the refined maps into per-Gaussian controls.",
    ),
    MethodComponent(
        component_id="gradient_modulation",
        paper_role="Apply editability-conditioned gradients to Gaussian parameter groups.",
        implementation_modules=("emma.algorithms.route_gradients",),
        primary_functions=(
            "build_route_gradient_gates",
            "apply_per_gaussian_route_gradients",
        ),
        recipe_fields=(),
        change_guide="Inspect the gates before the optimizer step or try no_gradient_modulation.",
    ),
    MethodComponent(
        component_id="adaptive_subdivision",
        paper_role="Select persistent under-represented parents and allocate variable children.",
        implementation_modules=(
            "emma.algorithms.parent_selector",
            "emma.algorithms.child_birth",
            "emma.algorithms.surface_subdivision",
            "emma.algorithms.topology_lineage",
        ),
        primary_functions=(
            "select_parent_indices",
            "allocate_child_counts",
            "materialize_families",
        ),
        recipe_fields=("selector.*", "variable_children.*"),
        change_guide="Follow parent selection, child counts and parent indices after subdivision.",
    ),
    MethodComponent(
        component_id="source_preservation",
        paper_role="Anchor protected source Gaussians while editable regions morph.",
        implementation_modules=(
            "emma.algorithms.source_anchor",
            "emma.algorithms.human_distribution",
        ),
        primary_functions=(
            "source_anchor_regularization",
            "human_distribution_prior_regularization",
        ),
        recipe_fields=(
            "routecore.xyz_residual_weight",
            "routecore.xyz_residual_margin",
        ),
        change_guide="Follow regularize to see how the source penalties enter the loss.",
    ),
    MethodComponent(
        component_id="animation_preservation",
        paper_role="Preserve distribution and kinematic behavior under unseen FLAME motion.",
        implementation_modules=(
            "emma.algorithms.human_distribution",
            "emma.algorithms.routecore_loop_runtime_phase",
            "emma.commands.export",
        ),
        primary_functions=(
            "human_distribution_prior_regularization",
            "run_optimization_iterations",
            "export",
        ),
        recipe_fields=(
            "routecore.distribution_mode",
            "routecore.kinematic_mode",
        ),
        change_guide="Compare the fitting prior with the held-out motion used at export.",
    ),
    MethodComponent(
        component_id="appearance_and_surface_objectives",
        paper_role="Match target appearance and finish hair/first-surface coverage.",
        implementation_modules=(
            "emma.algorithms.routecore_loop_runtime_phase",
            "emma.algorithms.photometric_losses",
            "emma.algorithms.canonical_mvc_monitor_loss",
            "emma.algorithms.first_surface_optimization",
        ),
        primary_functions=(
            "multiview_loss",
            "weighted_l1_loss",
            "weighted_image_gradient_loss",
            "canonical_mvc_monitor_loss",
            "run_phase",
        ),
        recipe_fields=(
            "routecore.mesh_rgb_weight",
            "routecore.mesh_rgb_gradient_weight",
            "first_surface.rgb_weight",
            "first_surface.coverage_weight",
        ),
        change_guide="Follow the mesh RGB term in multiview_loss into the feature gradient.",
    ),
    MethodComponent(
        component_id="evaluation_protocol",
        paper_role="Render held-out neutral/animation views and compute paper metrics.",
        implementation_modules=(
            "emma.pipeline.native_evaluation",
            "emma.evaluation.protocol",
            "emma.evaluation.image_metrics",
            "emma.evaluation.gcd",
            "emma.evaluation.coverage",
        ),
        primary_functions=(
            "load_evaluation_case",
            "run_native_image_metrics",
            "run_native_gcd",
            "run_native_coverage",
        ),
        recipe_fields=(),
        change_guide="Check cameras and motion before tracing each metric.",
    ),
)

METHOD_COMPONENTS: Mapping[str, MethodComponent] = MappingProxyType(
    {component.component_id: component for component in _COMPONENTS}
)


def component_inventory() -> tuple[dict[str, object], ...]:
    """Return a JSON-ready paper-order inventory."""

    return tuple(component.to_dict() for component in _COMPONENTS)


__all__ = ["METHOD_COMPONENTS", "MethodComponent", "component_inventory"]
