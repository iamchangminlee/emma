"""Result-affecting constants for the approved EMMS Full V11 recipe.

This module replaces ambient shell defaults with immutable typed values. The
values are intentionally explicit: changing any field defines a different
scientific recipe and must not silently reuse Full V11 artifacts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from emma.runtime.profile import fingerprint


@dataclass(frozen=True)
class CameraRecipe:
    camera_ids: str = "0-15"
    front_view_id: int = 16
    view_count: int = 17
    canonical_front_indices: str = "0"
    front_camera_ids: str = ""
    ga_timestep: int = 0
    motion_fields: str = "translation,rotation,neck_pose,jaw_pose,eyes_pose,expr"


@dataclass(frozen=True)
class RouteCoreRecipe:
    transport_blend: float = 0.5
    transport_normal_weight: float = 0.0
    transport_tangent_weight: float = 0.0
    distribution_mode: str = "full_local"
    kinematic_mode: str = "route_trust"
    xyz_residual_weight: float = 0.05
    xyz_residual_margin: float = 0.020
    opacity_mode: str = "frozen"
    scale_mode: str = "current"
    mesh_rgb_lowpass: int = 1
    mesh_rgb_weight: float = 0.8
    mesh_rgb_ssim_weight: float = 0.0
    mesh_rgb_gradient_weight: float = 0.2
    mesh_rgb_spurious_gradient_weight: float = 0.0
    mesh_rgb_spurious_gradient_margin: float = 0.01
    mesh_rgb_gaussian_mask_pad_value: float = 0.0
    runtime_mesh_outside_opacity_weight: float = 0.0
    runtime_mesh_outside_hard_cap_interval: int = 0
    runtime_mesh_outside_geometry_interval: int = 25
    runtime_mesh_outside_geometry_xyz_blend: float = 0.0
    runtime_mesh_outside_geometry_scale_decay: float = 1.0
    runtime_mesh_outside_geometry_fallback_start_iter: int = 150
    runtime_mesh_outside_geometry_fallback_opacity_cap: float = 0.001
    runtime_mesh_disconnected_alpha_threshold: float = 0.02
    runtime_mesh_disconnected_src_pres_max: float = 0.25
    runtime_mesh_disconnected_only: bool = True
    mesh_rgb_features_only: bool = True
    selective_app_split: bool = False


@dataclass(frozen=True)
class ScaleRouteRecipe:
    pixel_floor: float = 0.08
    hit_threshold: float = 0.05
    face_floor: float = 0.025
    quantile: float = 0.99


@dataclass(frozen=True)
class ParentSelectorRecipe:
    selection_mode: str = "persistent"
    min_seen_views: int = 4
    min_hit_views: int = 3
    min_persistence: float = 0.25
    min_mean_radius: float = 20.0
    min_child_footprint_px: float = 0.0
    min_mean_residual: float = 0.035
    min_mean_detail_gap: float = 0.003
    min_persistent_signal_mass: float = 0.0
    min_target_rgb_std: float = 0.060
    min_responsibility_mass: float = 5.0
    completion_min_seen_views: int = 3
    completion_min_hit_views: int = 1
    completion_min_mean_radius: float = 8.0
    completion_min_mean_residual: float = 0.08
    completion_min_mean_detail_gap: float = 0.002
    completion_min_target_rgb_std: float = 0.12
    tail_min_views: int = 2
    tail_min_signal_mass: float = 0.50
    tail_min_view_signal_mass: float = 0.05
    tail_min_mean_radius: float = 8.0
    tail_min_target_rgb_std: float = 0.04
    selection_layers: int = 0
    audit_max_parents: int = 512
    overflow_policy: str = "allow"
    selector_children_per_parent: int = 64
    surface_mixture_preserving: bool = True
    family_sh0_initialization: str = "rendered-target"
    allow_appended_editable: bool = True


@dataclass(frozen=True)
class VariableChildRecipe:
    child_buckets: tuple[int, ...] = (1, 4, 16, 64)
    deformation_4: float = 0.30
    deformation_16: float = 0.50
    deformation_64: float = 0.70
    capacity_need_4: float = 0.50
    capacity_need_16: float = 1.25
    capacity_need_64: float = 2.25
    capacity_floor: float = 0.001
    mesh_fg_threshold: float = 0.50
    current_alpha_threshold: float = 0.80
    boundary_margin: int = 4
    min_layer_weight: float = 0.002
    checkpoint_iteration: int = 400


@dataclass(frozen=True)
class HairToSkinRecipe:
    minimum_family_count: int = 64
    inherited_children_per_parent: int = 64
    normal_snap_max_abs_distance: float = -1.0
    appearance_iterations: int = 150
    surface_iterations: int = 150
    appearance_feature_lr: float = 0.01
    appearance_opacity_lr: float = 0.01
    surface_feature_lr: float = 0.0025
    surface_opacity_lr: float = 0.05
    surface_scaling_lr: float = 0.017
    surface_rotation_lr: float = 0.001


@dataclass(frozen=True)
class FirstSurfaceRecipe:
    phase_a_epochs: int = 20
    phase_b_epochs: int = 20
    phase_a_sh0_lr: float = 0.01
    phase_b_sh0_lr: float = 0.005
    phase_b_opacity_lr: float = 0.02
    rgb_weight: float = 1.0
    coverage_weight: float = 1.0
    alpha_floor: float = 0.97
    min_deficit: float = 0.03
    surface_depth_band: float = 0.04
    max_local_depth_range: float = 0.02
    mesh_fg_threshold: float = 0.98
    boundary_margin: int = 6
    front_reliable_threshold: float = 0.50
    mass_epsilon: float = 0.0
    max_mass_conservation_relative_error: float = 1.0e-4
    max_opacity: float = 0.995


@dataclass(frozen=True)
class FastPaths:
    cache_mv_pose_mesh_states: bool = True
    cache_canonical_targets_gpu: bool = True
    skip_unused_render_outputs: bool = True
    preserve_pose_cache_restore: bool = True
    defer_monitor_stats: bool = True
    skip_zero_weight_preparation: bool = True
    skip_routecore_diagnostics: bool = True
    skip_diagnostic_io: bool = True
    fast_provenance: bool = True
    final_only_io: bool = True


@dataclass(frozen=True)
class FullV11Recipe:
    recipe_id: str = "emms_gpt_full_v11"
    ablation: str = "full"
    random_seed: int = 0
    preblend: float = 0.5
    preblend_transport_floor: float = 0.5
    preblend_src_pres_max: float = 0.25
    coverage_support_enabled: bool = False
    coverage_epochs: int = 12
    warmup_iterations: int = 200
    joint_iterations: int = 300
    sh0_epochs: int = 10
    sh0_checkpoint_iteration: int = 400
    sh0_feature_lr: float = 0.01
    camera: CameraRecipe = field(default_factory=CameraRecipe)
    routecore: RouteCoreRecipe = field(default_factory=RouteCoreRecipe)
    scale_routes: ScaleRouteRecipe = field(default_factory=ScaleRouteRecipe)
    selector: ParentSelectorRecipe = field(default_factory=ParentSelectorRecipe)
    variable_children: VariableChildRecipe = field(default_factory=VariableChildRecipe)
    hair_to_skin: HairToSkinRecipe = field(default_factory=HairToSkinRecipe)
    first_surface: FirstSurfaceRecipe = field(default_factory=FirstSurfaceRecipe)
    fast: FastPaths = field(default_factory=FastPaths)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def fingerprint(self) -> str:
        return fingerprint(self.to_dict())

    @property
    def gradient_modulation_enabled(self) -> bool:
        """Whether spatial editability weights modulate optimization gradients.

        This is deliberately a derived property rather than a dataclass field.
        The approved Full V11 serialization and fingerprint therefore remain
        byte-for-byte unchanged while an ablation can select the historical
        control branch through its explicit ``ablation`` identity.
        """

        return self.ablation != "no_gradient_modulation"

    @property
    def animation_preservation_enabled(self) -> bool:
        """Whether distribution and kinematic preservation remain active."""

        return self.ablation != "no_anim_loss"

    @property
    def adaptive_subdivision_enabled(self) -> bool:
        """Whether persistent-parent selection and variable child birth run."""

        return self.ablation != "no_adaptive_subdivision"

    @property
    def editability_maps_enabled(self) -> bool:
        """Whether optimization consumes the learned spatial editability maps."""

        return self.ablation != "no_editability_maps"

    @property
    def target_mesh_refinement_enabled(self) -> bool:
        """Whether the target supporting mesh replaces the source mesh."""

        return self.ablation != "source_mesh_retained"


FULL_V11_RECIPE = FullV11Recipe()


FULL_RECIPE_ID = FULL_V11_RECIPE.recipe_id


class ExecutionRecipeError(RuntimeError):
    """Raised when a run requests a configuration other than the paper settings."""


def resolve_execution_recipe(recipe_id: str = FULL_RECIPE_ID) -> FullV11Recipe:
    if recipe_id != FULL_RECIPE_ID:
        raise ExecutionRecipeError(f"unsupported executable recipe: {recipe_id!r}")
    return FULL_V11_RECIPE


def execution_cache_run_id(run_id: str, recipe_id: str) -> str:
    resolve_execution_recipe(recipe_id)
    return run_id
