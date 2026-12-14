"""Camera, morphing and refinement settings used in the paper."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from emma.runtime.integrity import fingerprint


# These priors cover only the original Gaussians. New children have zero prior weight.
SOURCE_PRIORS = {
    "weight": "source_distribution_weight.npy",
    "color_dev": "source_color_dev.npy",
    "log_scale": "source_log_scale.npy",
    "log_scale_axes": "source_log_scale_axes.npy",
    "xyz_face_residual": "source_xyz_face_residual.npy",
}


@dataclass(frozen=True)
class CameraRecipe:
    camera_ids: str = "0-15"
    front_view_id: int = 16
    view_count: int = 17
    ga_timestep: int = 0
    motion_fields: str = "translation,rotation,neck_pose,jaw_pose,eyes_pose,expr"


@dataclass(frozen=True)
class ScaleRouteRecipe:
    pixel_floor: float = 0.08
    hit_threshold: float = 0.05
    face_floor: float = 0.025
    quantile: float = 0.99


@dataclass(frozen=True)
class ParentSelectorRecipe:
    min_seen_views: int = 4
    min_hit_views: int = 3
    min_persistence: float = 0.25
    min_mean_radius: float = 20.0
    min_mean_residual: float = 0.035
    min_mean_detail_gap: float = 0.003
    min_persistent_signal_mass: float = 0.0
    min_target_rgb_std: float = 0.060
    min_responsibility_mass: float = 5.0
    src_pres_threshold: float = 0.50
    tgt_app_threshold: float = 0.50


@dataclass(frozen=True)
class VariableChildRecipe:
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

    def __post_init__(self):
        allow_zero = {"boundary_margin", "front_reliable_threshold", "mass_epsilon"}
        for name, value in vars(self).items():
            if not math.isfinite(value) or value < 0 or (value == 0 and name not in allow_zero):
                raise ValueError(f"invalid surface refinement setting: {name}={value}")
        if self.mesh_fg_threshold > 1 or self.front_reliable_threshold > 1:
            raise ValueError("surface mask thresholds must be at most one")
        if max(self.alpha_floor, self.max_opacity, self.mass_epsilon) >= 1:
            raise ValueError("alpha floor, opacity cap and mass epsilon must be below one")


@dataclass(frozen=True)
class PaperSettings:
    recipe_id: str = "emms_gpt_full_v11"
    random_seed: int = 0
    preblend: float = 0.5
    preblend_transport_floor: float = 0.5
    preblend_src_pres_max: float = 0.25
    warmup_iterations: int = 200
    joint_iterations: int = 300
    sh0_epochs: int = 10
    sh0_checkpoint_iteration: int = 400
    sh0_feature_lr: float = 0.01
    camera: CameraRecipe = field(default_factory=CameraRecipe)
    scale_routes: ScaleRouteRecipe = field(default_factory=ScaleRouteRecipe)
    selector: ParentSelectorRecipe = field(default_factory=ParentSelectorRecipe)
    variable_children: VariableChildRecipe = field(default_factory=VariableChildRecipe)
    hair_to_skin: HairToSkinRecipe = field(default_factory=HairToSkinRecipe)
    first_surface: FirstSurfaceRecipe = field(default_factory=FirstSurfaceRecipe)

    @property
    def fingerprint(self) -> str:
        return fingerprint(asdict(self))


PAPER_SETTINGS = PaperSettings()
