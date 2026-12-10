"""Typed inputs and output layout for one target-preprocess execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from emma.case import IMAGE_ONLY_STYLE, Case
from emma.contracts.serialization import fingerprint_json
from emma.pipeline.candidate_case import CandidateCasePlan
from emma.runtime.preprocess_assets import PreprocessAssets, verify_preprocess_assets


@dataclass(frozen=True)
class TargetPreprocessRecipe:
    """Closed scientific configuration for target PNG to textured target mesh."""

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
    clean_feather_width: float = 4.0
    inward_release_width: int = 32
    inward_release_exclusions: str = "ears,eyeballs"

    checker_size: int = 28
    checker_alpha: float = 0.28
    checker_dark: str = "105,105,105"
    checker_light: str = "235,235,235"
    checker_outline_width: int = 0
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
        return fingerprint_json(asdict(self))

    def flux2_seed(self, case: Case) -> int:
        """Return the paper-selected completion seed for one canonical case."""

        if case.selected_target_group == "canonical":
            if case.selected_target_seed is not None:
                raise ValueError("canonical preprocess case must not carry a selected seed")
            return self.flux2_default_seed
        if case.selected_target_group not in {"megamind_selected", "bold_selected"}:
            raise ValueError(
                f"unknown selected-target group: {case.selected_target_group!r}"
            )
        if case.selected_target_seed is None:
            raise ValueError("selected preprocess case is missing its Flux2 seed")
        return case.selected_target_seed

    def prompt(self, case: Case) -> str:
        if case.identity == "custom" and case.style == IMAGE_ONLY_STYLE:
            return FINAL_TEXTURE_PROMPT.replace("{style}-style character", "character in the style of tile 0")
        return FINAL_TEXTURE_PROMPT.format(style=case.style)


TARGET_PREPROCESS_RECIPE = TargetPreprocessRecipe()


@dataclass(frozen=True)
class TargetPreprocessInputs:
    target_image: Path
    source_checkpoint: Path
    source_scene: Path
    front_camera: Path


@dataclass(frozen=True)
class TargetPreprocessPaths:
    root: Path
    logs: Path
    receipts: Path
    depth_normal: Path
    source_init: Path
    vhap_tmp: Path
    vhap_track: Path
    vhap_results: Path
    raw_compare: Path
    vhap_direct: Path
    alpha_mismatch: Path
    silhouette_align: Path
    aligned_compare: Path
    landmark_align: Path
    aligned_depth_normal: Path
    mesh_first: Path
    texture_first: Path
    final_texture: Path
    manifest: Path

    @classmethod
    def build(cls, plan: CandidateCasePlan) -> "TargetPreprocessPaths":
        root = plan.case_root / "preprocess"
        final_texture = root / "target" / "headonly_final_densefront_clean_inward32_noeareye_v1"
        return cls(
            root=root,
            logs=root / "_logs",
            receipts=root / "_stage_receipts",
            depth_normal=root / "target" / "depth-normal",
            source_init=root / "source" / "bound-vhap-init",
            vhap_tmp=root / "target" / "vhap-tmp",
            vhap_track=root / "target" / "vhap-track",
            vhap_results=root / "target" / "vhap-results",
            raw_compare=root / "target" / "raw-shape-static-check",
            vhap_direct=root / "target" / "vhap-direct-front",
            alpha_mismatch=root / "target" / "front-alpha-mismatch",
            silhouette_align=root / "target" / "silhouette-alignment",
            aligned_compare=root / "target" / "aligned-shape-static-check",
            landmark_align=root / "target" / "landmark-alignment",
            aligned_depth_normal=root / "target" / "aligned-depth-normal",
            mesh_first=root / "target" / "mesh-first",
            texture_first=root / "target" / "texture-first",
            final_texture=final_texture,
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
    def final_steps(self) -> tuple[Path, ...]:
        names = (
            "00_fresh_front_target",
            "01_dense_front_projection",
            "02_front_refit_nomask_i100",
            "03_base_renders",
            "04_clean_front_mask",
            "05_inward32_noeareye_masks",
            "06_checker",
            "07_flux2",
            "08_consensus",
            "09_final_actual_render",
            "10_review",
        )
        return tuple(self.final_texture / name for name in names)

    @property
    def final_front(self) -> Path:
        return self.landmark_align / "front_lmk_aligned_to_ga_mesh.png"

    @property
    def final_param(self) -> Path:
        return self.final_steps[2] / "ga_front_refit_shape_static.npz"

    @property
    def final_obj(self) -> Path:
        return self.final_steps[8] / "consensus_texture_mesh.obj"

    @property
    def final_mtl(self) -> Path:
        return self.final_steps[8] / "consensus_texture_mesh.mtl"

    @property
    def final_texture_image(self) -> Path:
        return self.final_steps[8] / "consensus_blended_texture.png"

    @property
    def raw_target_template(self) -> Path:
        candidates = sorted(
            self.vhap_track.glob(
                "*/**/train/mesh/frame_00000_2499_rgb_init_offset.obj"
            ),
            key=lambda path: path.as_posix(),
        )
        if not candidates:
            return self.vhap_track / "MISSING-frame_00000_2499_rgb_init_offset.obj"
        # The historical runner selected the lexicographically latest dated
        # VHAP track. A fresh EMMS run normally contains exactly one candidate;
        # retaining the same rule also makes interrupted diagnostics explicit.
        return candidates[-1]


@dataclass(frozen=True)
class TargetPreprocessContext:
    plan: CandidateCasePlan
    recipe: TargetPreprocessRecipe
    inputs: TargetPreprocessInputs
    paths: TargetPreprocessPaths
    assets: PreprocessAssets


def load_target_preprocess_context(
    plan: CandidateCasePlan,
    *,
    recipe: TargetPreprocessRecipe = TARGET_PREPROCESS_RECIPE,
) -> TargetPreprocessContext:
    records = {
        str(record["logical_path"]): Path(str(record["path"]))
        for record in plan.records
    }
    case = plan.case
    prefix = f"{case.identity}/{case.style}/{case.variant}"
    inputs = TargetPreprocessInputs(
        target_image=records[f"targets/{prefix}.png"],
        source_checkpoint=records[f"sources/{case.identity}/chkpnt600000.pth"],
        source_scene=records[f"sources/{case.identity}/scene"],
        front_camera=records[f"cameras/training/{case.identity}.json"],
    )
    for path in inputs.__dict__.values():
        if not path.exists() or path.is_symlink():
            raise FileNotFoundError(path)
    return TargetPreprocessContext(
        plan=plan,
        recipe=recipe,
        inputs=inputs,
        paths=TargetPreprocessPaths.build(plan),
        assets=verify_preprocess_assets(),
    )


FINAL_TEXTURE_PROMPT = """This is a multi-view render sheet of the same {style}-style character on a white background.

Tile 0 is the fixed high-quality frontal style and identity reference and must remain unchanged.
All remaining tiles are mesh-rendered side and context views of the same textured 3D head model.

The checkerboard pattern is a temporary texture-completion guide drawn only on incomplete texture regions. The checkerboard and its flat underpaint are not part of the character texture and must disappear completely, while the underlying mesh surface remains visible.

Complete every checkerboard region according to its local material. Continue nearby skin, scalp, ear, jaw, neck, hair, hairline, sideburn, and back-head material seamlessly. Use tile 0 as the global authority for identity, skin tone, hair tone, material style, and detail. When the local material is ambiguous, prefer the nearest completed non-checker surface in the same tile.

Do not copy checker colors or flat underpaint. Do not leave beige, pink, tan, gray, white, transparent-looking human-template residue, checker traces, halos, or hard seams. Do not remove dark hair or replace hair with skin. Do not erase checkerboard foreground regions.

Preserve every non-checkerboard region as much as possible. Preserve the exact camera angle, viewpoint, pose, expression, silhouette, mesh outline, tile order, white background, and already-good facial details. Do not change geometry, shift the silhouette, add new structures, or turn side and back views into frontal views.
"""
