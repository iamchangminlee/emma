"""Typed inputs and output layout for one target-preprocess execution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from emma.pipeline.candidate_case import CandidateCasePlan
from emma.preprocessing.recipe import TARGET_PREPROCESS_RECIPE, TargetPreprocessRecipe
from emma.runtime.preprocess_assets import PreprocessAssets, verify_preprocess_assets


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


__all__ = [
    "TargetPreprocessContext",
    "TargetPreprocessInputs",
    "TargetPreprocessPaths",
    "load_target_preprocess_context",
]
