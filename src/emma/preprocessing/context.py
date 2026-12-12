"""Typed inputs and output layout for one target-preprocess execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from emma.case import IMAGE_ONLY_STYLE, Case
from emma.paths import EMMS_SOURCE_ROOT
from emma.optimization.settings import PAPER_SETTINGS
from emma.runtime.dependency_lock import LOCK_PATH
from emma.runtime.integrity import fingerprint, sha256_file
from emma.runtime.release import SOURCE, source_fingerprint
from emma.pipeline.inputs import EditPlan, EditInputs
from emma.runtime.preprocess_assets import LOCK_PATH as ASSET_LOCK, PreprocessAssets, verify_preprocess_assets


@dataclass(frozen=True)
class TargetPreprocessRecipe:
    """Settings for fitting and texturing the target head from a portrait."""

    recipe_id: str = "emms_target_preprocess_v1"
    ga_iteration: int = 600_000
    ga_timestep: int = 0
    front_id: int = 0
    side_camera_ids: str = "0-15"
    motion_fields: str = "translation,rotation,neck_pose,jaw_pose,eyes_pose,expr"

    depth_model_revision: str = "5426e4f0f36572d16453bbda7a8389317b1bef99"
    depth_model_name: str = "depth-anything/Depth-Anything-V2-Small-hf"
    depth_weight: float = 0.035
    normal_weight: float = 0.005
    vhap_offset_laplacian_weight: float = 1_000_000.0
    vhap_offset_rigid_weight: float = 300.0

    mesh_first_iterations: int = 300
    mesh_first_lr: float = 0.035
    mesh_first_rgb_weight: float = 5.0
    mesh_first_alpha_weight: float = 8.0
    shape_lr: float = 0.005
    static_lr: float = 0.0005
    shape_regularization_weight: float = 0.3
    static_regularization_weight: float = 300.0
    static_smooth_weight: float = 1_000_000.0
    static_rigid_weight: float = 300.0
    max_static_norm: float = 0.05

    texture_iterations: int = 300
    texture_lr: float = 0.035
    texture_rgb_weight: float = 30.0
    texture_prior_weight: float = 0.025
    texture_tv_weight: float = 0.0015
    texture_size: int = 2048

    dense_front_refit_iterations: int = 100
    dense_front_refit_lr: float = 0.008
    dense_front_refit_rgb_weight: float = 30.0
    dense_front_refit_prior_weight: float = 0.025
    dense_front_refit_tv_weight: float = 0.001
    dense_front_feather_sigma: float = 2.0

    clean_min_component_pixels: int = 3000
    clean_closing_iterations: int = 8
    clean_opening_iterations: int = 2
    clean_smooth_sigma: float = 4.0
    clean_smooth_threshold: float = 0.5
    clean_feather_width: float = 4.0  # Preserve the fingerprint of existing runs.
    inward_release_width: int = 32
    inward_release_exclusions: str = "ears,eyeballs"

    checker_size: int = 28
    checker_alpha: float = 0.28
    checker_dark: str = "105,105,105"
    checker_light: str = "235,235,235"
    checker_outline_width: int = 0  # Included in the fingerprint of existing runs.
    checker_underpaint_alpha: float = 0.92

    flux2_default_seed: int = 3337
    flux2_steps: int = 14
    flux2_guidance_scale: float = 3.2
    flux2_max_area: int = 1_200_000
    flux2_tile_width: int = 336
    flux2_tile_height: int = 488
    flux2_padding: int = 16

    consensus_target_blur: float = 2.0
    consensus_robust_scale: float = 0.08
    consensus_robust_weight_floor: float = 0.05
    consensus_variance_scale: float = 0.04
    consensus_min_alpha: float = 0.35
    consensus_uv_splat_radius: int = 2
    consensus_blend_power: float = 0.85

    @property
    def fingerprint(self) -> str:
        return fingerprint(asdict(self))

    def producer(self, case: Case) -> str:
        """Identify the code and effective prompt behind each saved preprocessing step."""
        sources = [path.relative_to(SOURCE).as_posix() for path in (SOURCE / "preprocessing").rglob("*.py")]
        sources.extend((
            "algorithms/morphing/optimizer/views/cameras.py",
            "rendering/camera_geometry.py",
            "runtime/seeded_python.py",
            "runtime/gpu.py",
            "runtime/environments.py",
            "runtime/preprocess_assets.py",
        ))
        return fingerprint({
            "implementation": source_fingerprint(sources),
            "recipe": self.fingerprint,
            "prompt": self.prompt(case),
            "seed": PAPER_SETTINGS.random_seed,
            "runtime": sha256_file(LOCK_PATH),
            "asset_lock": sha256_file(ASSET_LOCK),
            "profiles": {
                name: sha256_file(EMMS_SOURCE_ROOT / "environment/linux" / f"{name}.json")
                for name in ("core", "ga", "vhap", "flux")
            },
        })

    def prompt(self, case: Case) -> str:
        if case.style == IMAGE_ONLY_STYLE:
            return FINAL_TEXTURE_PROMPT.replace("{style}-style character", "character in the style of tile 0")
        return FINAL_TEXTURE_PROMPT.format(style=case.style)


TARGET_PREPROCESS_RECIPE = TargetPreprocessRecipe()


@dataclass(frozen=True)
class TargetPreprocessPaths:
    root: Path
    logs: Path
    receipts: Path
    depth_normal: Path
    source_init: Path
    sequence: str
    vhap_tmp: Path
    vhap_track: Path
    vhap_results: Path
    raw_compare: Path
    silhouette_align: Path
    landmark_align: Path
    aligned_depth_normal: Path
    mesh_first: Path
    frontal_target: Path
    front_projection: Path
    front_refit: Path
    base_renders: Path
    protected_uv: Path
    checker: Path
    completion: Path
    consensus: Path
    manifest: Path

    @classmethod
    def build(cls, plan: EditPlan) -> "TargetPreprocessPaths":
        root = plan.case_root / "preprocess"
        final_texture = root / "target" / "headonly_final_densefront_clean_inward32_noeareye_v1"
        return cls(
            root=root,
            logs=root / "_logs",
            receipts=root / "_stage_receipts",
            depth_normal=root / "target" / "depth-normal",
            source_init=root / "source" / "bound-vhap-init",
            sequence=f"{plan.case.identity}_{plan.case.style}_{plan.case.variant}",
            vhap_tmp=root / "target" / "vhap-tmp",
            vhap_track=root / "target" / "vhap-track",
            vhap_results=root / "target" / "vhap-results",
            raw_compare=root / "target" / "raw-shape-static-check",
            silhouette_align=root / "target" / "silhouette-alignment",
            landmark_align=root / "target" / "landmark-alignment",
            aligned_depth_normal=root / "target" / "aligned-depth-normal",
            mesh_first=root / "target" / "mesh-first",
            frontal_target=final_texture / "00_fresh_front_target",
            front_projection=final_texture / "01_dense_front_projection",
            front_refit=final_texture / "02_front_refit_nomask_i100",
            base_renders=final_texture / "03_base_renders",
            protected_uv=final_texture / "05_inward32_noeareye_masks",
            checker=final_texture / "06_checker",
            completion=final_texture / "07_flux2",
            consensus=final_texture / "08_consensus",
            manifest=plan.preprocess_manifest,
        )

    @property
    def source_neutral_motion(self) -> Path:
        return self.source_init / "source_bound_shape_static_init.npz"

    @property
    def source_side_motion(self) -> Path:
        return self.source_init / "source_t0_rigid_neutral_face_motion.npz"

    @property
    def source_full_motion(self) -> Path:
        return self.source_init / "source_t0_full_motion.npz"

    @property
    def final_front(self) -> Path:
        return self.landmark_align / "front_lmk_aligned_to_ga_mesh.png"

    @property
    def front_refit_mesh(self) -> Path:
        return self.front_refit / "ga_front_refit_mesh.obj"

    @property
    def front_refit_texture(self) -> Path:
        return self.front_refit / "ga_front_refit_texture.png"

    @property
    def protect_mask(self) -> Path:
        return self.protected_uv / "core_clean_front_protect_mask.png"

    @property
    def consensus_update_mask(self) -> Path:
        return self.protected_uv / "inward_release_consensus_update_w32.png"

    @property
    def checker_mesh(self) -> Path:
        return self.checker / "binary_mask_mesh.obj"

    @property
    def checker_texture(self) -> Path:
        return self.checker / "binary_mask_texture.png"

    @property
    def checker_views(self) -> Path:
        return self.checker / "overlay_input_views"

    @property
    def checker_mask_views(self) -> Path:
        return self.checker / "binary_mask_render_views"

    @property
    def reference_views(self) -> Path:
        return self.base_renders / "with_front_reference"

    @property
    def completed_views(self) -> Path:
        return self.completion / "refined_views"

    @property
    def front_projection_coverage(self) -> Path:
        return self.front_projection / "dense_front_coverage_mask.png"

    @property
    def final_param(self) -> Path:
        return self.front_refit / "ga_front_refit_shape_static.npz"

    @property
    def final_obj(self) -> Path:
        return self.consensus / "consensus_texture_mesh.obj"

    @property
    def final_mtl(self) -> Path:
        return self.consensus / "consensus_texture_mesh.mtl"

    @property
    def final_texture_image(self) -> Path:
        return self.consensus / "consensus_blended_texture.png"

    @property
    def track_pattern(self) -> str:
        return f"{self.sequence}/*/train/mesh/frame_00000_2499_rgb_init_offset.obj"

    def is_track_mesh(self, path: Path) -> bool:
        if not path.is_relative_to(self.vhap_track):
            return False
        relative = path.relative_to(self.vhap_track)
        return len(relative.parts) == 5 and relative.match(self.track_pattern)

    @property
    def tracked_parameters(self) -> Path:
        return self.vhap_results / self.sequence / "flame/tracked_flame_params_30.npz"

    @property
    def aligned_silhouette(self) -> Path:
        return self.silhouette_align / "front_style_synthfront_shape_static_aligned_headonly.png"

    @property
    def tracked_front(self) -> Path:
        return self.vhap_results / self.sequence / "nerf_export_epoch30/images/00000_00.png"

    @property
    def landmark_fallback(self) -> tuple[Path, Path]:
        work = self.vhap_tmp / self.sequence
        return work / "landmark2d/STAR/cam_0.npz", work / f"{self.sequence}_000000.png"

    @property
    def initial_mesh(self) -> Path:
        return self.mesh_first / "ga_front_refit_mesh.obj"

    @property
    def initial_flame(self) -> Path:
        return self.mesh_first / "ga_front_refit_shape_static.npz"

    @property
    def projected_front(self) -> tuple[Path, Path, Path]:
        """Base atlas, projected atlas and observed UV texels, in blending order."""
        return tuple(self.front_projection / name for name in (
            "base_texture.png", "consensus_blended_texture.png", "side_observed_vote_mask.png",
        ))

    @property
    def dense_front_mesh(self) -> Path:
        return self.front_projection / "dense_front_projection_mesh.obj"

    @property
    def dense_front_texture(self) -> Path:
        return self.front_projection / "dense_front_projection_texture.png"


@dataclass(frozen=True)
class TargetPreprocessContext:
    plan: EditPlan
    recipe: TargetPreprocessRecipe
    inputs: EditInputs
    paths: TargetPreprocessPaths
    assets: PreprocessAssets
    producer: str


def load_target_preprocess_context(
    plan: EditPlan,
    *,
    recipe: TargetPreprocessRecipe = TARGET_PREPROCESS_RECIPE,
) -> TargetPreprocessContext:
    return TargetPreprocessContext(
        plan=plan,
        recipe=recipe,
        inputs=plan.inputs,
        paths=TargetPreprocessPaths.build(plan),
        assets=verify_preprocess_assets(),
        producer=recipe.producer(plan.case),
    )


FINAL_TEXTURE_PROMPT = """This is a multi-view render sheet of the same {style}-style character on a white background.

Tile 0 is the fixed high-quality frontal style and identity reference and must remain unchanged.
All remaining tiles are mesh-rendered side and context views of the same textured 3D head model.

The checkerboard pattern is a temporary texture-completion guide drawn only on incomplete texture regions. The checkerboard and its flat underpaint are not part of the character texture and must disappear completely, while the underlying mesh surface remains visible.

Complete every checkerboard region according to its local material. Continue nearby skin, scalp, ear, jaw, neck, hair, hairline, sideburn, and back-head material seamlessly. Use tile 0 as the global authority for identity, skin tone, hair tone, material style, and detail. When the local material is ambiguous, prefer the nearest completed non-checker surface in the same tile.

Do not copy checker colors or flat underpaint. Do not leave beige, pink, tan, gray, white, transparent-looking human-template residue, checker traces, halos, or hard seams. Do not remove dark hair or replace hair with skin. Do not erase checkerboard foreground regions.

Preserve every non-checkerboard region as much as possible. Preserve the exact camera angle, viewpoint, pose, expression, silhouette, mesh outline, tile order, white background, and already-good facial details. Do not change geometry, shift the silhouette, add new structures, or turn side and back views into frontal views.
"""
