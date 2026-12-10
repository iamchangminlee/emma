"""Explicit argv builders for the fixed target-preprocess graph."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from emma.preprocessing.context import TargetPreprocessContext
from emma.preprocessing.process import PYTHON
from emma.runtime.scientific_smoke import SCIENTIFIC_RUNTIME


TOOLS = SCIENTIFIC_RUNTIME / "ems4d" / "tools"


def module(name: str, *args: str | Path) -> list[str | Path]:
    return [PYTHON, "-m", name, *args]


def script(path: Path, *args: str | Path) -> list[str | Path]:
    return [PYTHON, path, *args]


def depth_normal(context: TargetPreprocessContext) -> list[str | Path]:
    return module(
        "emma.preprocessing.tools.prepare_depth_normal",
        "--image",
        context.inputs.target_image,
        "--out-dir",
        context.paths.depth_normal,
        "--depth-model",
        context.assets.depth_model,
        "--dsine-root",
        context.assets.dsine_root,
        "--dsine-ckpt",
        context.assets.dsine_checkpoint,
        "--device",
        "cuda:0",
    )


def source_init(
    context: TargetPreprocessContext, *, copy_motion: bool
) -> list[str | Path]:
    output = (
        context.paths.source_full_motion
        if copy_motion
        else context.paths.source_neutral_motion
    )
    summary = output.with_suffix(".summary.json")
    command: list[str | Path] = [
        PYTHON,
        TOOLS / "export_vhap_init_from_ga.py",
        "--checkpoint",
        context.inputs.source_checkpoint,
        "--source-path",
        context.inputs.source_scene,
        "--output-npz",
        output,
        "--summary-json",
        summary,
        "--ga-timestep",
        str(context.recipe.ga_timestep),
    ]
    if copy_motion:
        command.append("--copy-source-motion")
    return command


def neutralize_side_motion(context: TargetPreprocessContext) -> list[str | Path]:
    return module(
        "emma.preprocessing.tools.source_motion",
        "--source",
        context.paths.source_full_motion,
        "--output",
        context.paths.source_side_motion,
        "--summary",
        context.paths.source_side_motion.with_suffix(".summary.json"),
    )


def vhap(
    context: TargetPreprocessContext, *, python: Path = PYTHON
) -> list[str | Path]:
    recipe = context.recipe
    sequence = f"{context.plan.case.identity}_{context.plan.case.style}_{context.plan.case.variant}"
    return script(
        context.assets.vhap_runtime / "run_vhap_gptimage2.py",
        "--image",
        context.inputs.target_image,
        "--sequence",
        sequence,
        "--tmp-root",
        context.paths.vhap_tmp,
        "--output-root",
        context.paths.vhap_track,
        "--result-root",
        context.paths.vhap_results,
        "--vhap-root",
        context.assets.vhap_runtime,
        "--python-bin",
        python,
        "--init-flame-param",
        context.paths.source_neutral_motion,
        "--depth-map",
        context.paths.depth_normal / "depth.png",
        "--depth-mask",
        context.paths.depth_normal / "depth_mask.png",
        "--normal-map",
        context.paths.depth_normal / "dsine_normal.npy",
        "--use-depth-map",
        "--use-normal-map",
        "--w-photo-depth",
        str(recipe.depth_weight),
        "--w-photo-normal",
        str(recipe.normal_weight),
        "--w-reg-offset-lap",
        str(recipe.vhap_offset_laplacian_weight),
        "--w-reg-offset-rigid",
        str(recipe.vhap_offset_rigid_weight),
        "--force",
        "--keep-tmp",
    )


def _vhap_param(context: TargetPreprocessContext) -> Path:
    sequence = f"{context.plan.case.identity}_{context.plan.case.style}_{context.plan.case.variant}"
    return context.paths.vhap_results / sequence / "flame" / "tracked_flame_params_30.npz"


def _vhap_export_front(context: TargetPreprocessContext) -> Path:
    sequence = _vhap_sequence(context)
    return context.paths.vhap_results / sequence / "nerf_export_epoch30" / "images" / "00000_00.png"


def _vhap_sequence(context: TargetPreprocessContext) -> str:
    case = context.plan.case
    return f"{case.identity}_{case.style}_{case.variant}"


def _vhap_saved_landmarks(context: TargetPreprocessContext) -> Path:
    sequence = _vhap_sequence(context)
    return context.paths.vhap_tmp / sequence / "landmark2d" / "STAR" / "cam_0.npz"


def _vhap_landmark_reference(context: TargetPreprocessContext) -> Path:
    sequence = _vhap_sequence(context)
    return context.paths.vhap_tmp / sequence / f"{sequence}_000000.png"


def render_check(
    context: TargetPreprocessContext, *, textured_obj: Path
) -> list[str | Path]:
    recipe = context.recipe
    return script(
        TOOLS / "front_setup.py",
        "render-check",
        "--checkpoint",
        context.inputs.source_checkpoint,
        "--source-path",
        context.inputs.source_scene,
        "--vhap-param",
        _vhap_param(context),
        "--front-image",
        context.inputs.target_image,
        "--texture-obj",
        textured_obj,
        "--output-dir",
        context.paths.raw_compare,
        "--camera-ids",
        recipe.side_camera_ids,
        "--front-id",
        str(recipe.front_id),
        "--ga-timestep",
        str(recipe.ga_timestep),
        "--motion-npz",
        context.paths.source_neutral_motion,
        "--motion-fields",
        recipe.motion_fields,
        "--front-camera-json",
        context.inputs.front_camera,
    )


def silhouette_align(context: TargetPreprocessContext) -> list[str | Path]:
    return script(
        TOOLS / "front_setup.py",
        "align",
        "--source-image",
        _vhap_export_front(context),
        "--mesh-alpha",
        context.paths.raw_compare / "bound_mesh_alpha_00.png",
        "--output-dir",
        context.paths.silhouette_align,
        "--output-name",
        "front_style_synthfront_shape_static_aligned_headonly.png",
        "--scale-min",
        "0.84",
        "--scale-max",
        "1.10",
        "--scale-step",
        "0.01",
        "--dx-range",
        "48",
        "--dy-range",
        "48",
        "--coarse-step",
        "4",
        "--search-width",
        "160",
    )


def reuse_aligned_check(context: TargetPreprocessContext) -> list[str | Path]:
    return script(
        TOOLS / "reuse_shape_static_check.py",
        "--source-dir",
        context.paths.raw_compare,
        "--output-dir",
        context.paths.aligned_compare,
        "--front-image",
        context.paths.silhouette_align
        / "front_style_synthfront_shape_static_aligned_headonly.png",
        "--front-id",
        str(context.recipe.front_id),
    )


def landmark_align(context: TargetPreprocessContext) -> list[str | Path]:
    return script(
        TOOLS / "align_front_by_landmarks.py",
        "--source-image",
        context.paths.silhouette_align
        / "front_style_synthfront_shape_static_aligned_headonly.png",
        "--target-image",
        context.paths.aligned_compare / "mesh_texture_render_00.png",
        "--output-dir",
        context.paths.landmark_align,
        "--output-name",
        "front_lmk_aligned_to_ga_mesh.png",
        "--backend",
        "star",
        "--anchor-mode",
        "stable",
    )


def landmark_align_saved_source(
    context: TargetPreprocessContext,
) -> list[str | Path]:
    """Reproduce the EMS4D saved-VHAP-source-landmark recovery."""

    return script(
        TOOLS / "align_front_from_saved_landmarks.py",
        "--source-image",
        context.paths.silhouette_align
        / "front_style_synthfront_shape_static_aligned_headonly.png",
        "--source-landmarks",
        _vhap_saved_landmarks(context),
        "--source-landmark-reference-image",
        _vhap_landmark_reference(context),
        "--source-prealign-summary",
        context.paths.silhouette_align / "summary.json",
        "--target-image",
        context.paths.aligned_compare / "mesh_texture_render_00.png",
        "--output-dir",
        context.paths.landmark_align,
        "--output-name",
        "front_lmk_aligned_to_ga_mesh.png",
        "--max-mean-error",
        "15.0",
    )


def landmark_align_reference_target(
    context: TargetPreprocessContext,
    *,
    reference_target_summary: Path,
) -> list[str | Path]:
    """Reproduce the EMS4D saved-source/reference-target recovery."""

    return script(
        TOOLS / "align_front_from_saved_and_reference_target_landmarks.py",
        "--source-image",
        context.paths.silhouette_align
        / "front_style_synthfront_shape_static_aligned_headonly.png",
        "--source-landmarks",
        _vhap_saved_landmarks(context),
        "--source-landmark-reference-image",
        _vhap_landmark_reference(context),
        "--source-prealign-summary",
        context.paths.silhouette_align / "summary.json",
        "--target-image",
        context.paths.aligned_compare / "mesh_texture_render_00.png",
        "--reference-target-summary",
        reference_target_summary,
        "--output-dir",
        context.paths.landmark_align,
        "--output-name",
        "front_lmk_aligned_to_ga_mesh.png",
        "--min-scale",
        "0.75",
        "--max-scale",
        "1.25",
        "--max-mean-error",
        "15.0",
        "--max-translation",
        "120.0",
    )


def warp_depth_normal(context: TargetPreprocessContext) -> list[str | Path]:
    return script(
        TOOLS / "warp_depth_normal_by_alignment.py",
        "--alignment-summary",
        context.paths.landmark_align / "summary.json",
        "--depth-map",
        context.paths.depth_normal / "depth.png",
        "--depth-mask",
        context.paths.depth_normal / "depth_mask.png",
        "--normal-map",
        context.paths.depth_normal / "dsine_normal.npy",
        "--reference-image",
        context.paths.final_front,
        "--output-dir",
        context.paths.aligned_depth_normal,
    )


def mesh_first(context: TargetPreprocessContext, *, textured_obj: Path) -> list[str | Path]:
    recipe = context.recipe
    return script(
        TOOLS / "ga_front_texture_refit.py",
        "--source-path",
        context.inputs.source_scene,
        "--checkpoint",
        context.inputs.source_checkpoint,
        "--texture-obj",
        textured_obj,
        "--vhap-param",
        _vhap_param(context),
        "--front-image",
        context.paths.final_front,
        "--output-dir",
        context.paths.mesh_first,
        "--front-id",
        str(recipe.front_id),
        "--ga-timestep",
        str(recipe.ga_timestep),
        "--motion-npz",
        context.paths.source_neutral_motion,
        "--motion-fields",
        recipe.motion_fields,
        "--front-camera-json",
        context.inputs.front_camera,
        "--texture-size",
        str(recipe.texture_size),
        "--iters",
        str(recipe.mesh_first_iterations),
        "--lr",
        str(recipe.mesh_first_lr),
        "--rgb-weight",
        str(recipe.mesh_first_rgb_weight),
        "--prior-weight",
        str(recipe.texture_prior_weight),
        "--tv-weight",
        str(recipe.texture_tv_weight),
        "--optimize-mesh",
        "--freeze-texture",
        "--shape-lr",
        str(recipe.shape_lr),
        "--static-lr",
        str(recipe.static_lr),
        "--shape-reg-weight",
        str(recipe.shape_regularization_weight),
        "--static-reg-weight",
        str(recipe.static_regularization_weight),
        "--static-smooth-weight",
        str(recipe.static_smooth_weight),
        "--static-rigid-weight",
        str(recipe.static_rigid_weight),
        "--max-static-norm",
        str(recipe.max_static_norm),
        "--target-alpha-weight",
        str(recipe.mesh_first_alpha_weight),
        "--target-alpha-thr",
        "0.04",
        "--depth-map",
        context.paths.aligned_depth_normal / "depth.png",
        "--depth-mask",
        context.paths.aligned_depth_normal / "depth_mask.png",
        "--normal-map",
        context.paths.aligned_depth_normal / "dsine_normal.npy",
        "--depth-weight",
        str(recipe.depth_weight),
        "--normal-weight",
        str(recipe.normal_weight),
        "--depth-loss-mode",
        "l1",
        "--save-every",
        "50",
    )


def render_mesh(
    context: TargetPreprocessContext,
    *,
    aligned_obj: Path,
    target_param: Path,
    texture_obj: Path,
    output_dir: Path,
    use_front_reference: bool,
) -> list[str | Path]:
    recipe = context.recipe
    flag = "--use-front-reference" if use_front_reference else "--no-use-front-reference"
    return script(
        TOOLS / "render_mesh_views.py",
        "--source-path",
        context.inputs.source_scene,
        "--checkpoint",
        context.inputs.source_checkpoint,
        "--aligned-obj",
        aligned_obj,
        "--vhap-param",
        target_param,
        "--texture-obj",
        texture_obj,
        "--front-image",
        context.paths.final_front,
        "--output-dir",
        output_dir,
        "--camera-ids",
        recipe.side_camera_ids,
        "--front-id",
        str(recipe.front_id),
        "--front-camera-json",
        context.inputs.front_camera,
        "--ga-timestep",
        str(recipe.ga_timestep),
        "--motion-npz",
        context.paths.source_neutral_motion,
        "--motion-fields",
        recipe.motion_fields,
        "--side-motion-npz",
        context.paths.source_side_motion,
        "--side-motion-fields",
        recipe.motion_fields,
        flag,
        "--spp",
        "1",
        "--expected-view-count",
        "17",
    )


def dense_front_projection(context: TargetPreprocessContext) -> list[str | Path]:
    steps = context.paths.final_steps
    recipe = context.recipe
    return script(
        TOOLS / "build_uv_consensus_texture.py",
        "--source-path",
        context.inputs.source_scene,
        "--checkpoint",
        context.inputs.source_checkpoint,
        "--aligned-obj",
        context.paths.mesh_first / "ga_front_refit_mesh.obj",
        "--vhap-param",
        context.paths.mesh_first / "ga_front_refit_shape_static.npz",
        "--target-dir",
        steps[0],
        "--output-dir",
        steps[1],
        "--camera-ids",
        "",
        "--front-id",
        str(recipe.front_id),
        "--front-camera-json",
        context.inputs.front_camera,
        "--ga-timestep",
        str(recipe.ga_timestep),
        "--motion-npz",
        context.paths.source_neutral_motion,
        "--motion-fields",
        recipe.motion_fields,
        "--texture-size",
        str(recipe.texture_size),
        "--min-alpha",
        str(recipe.consensus_min_alpha),
        "--uv-splat-radius",
        str(recipe.consensus_uv_splat_radius),
        "--min-count",
        "1.0",
        "--consensus-reduction",
        "mean",
        "--force-observed-replace",
        "--save-view-projections",
    )


def prepare_dense_front(context: TargetPreprocessContext) -> list[str | Path]:
    return module(
        "emma.preprocessing.tools.prepare_dense_front_texture",
        "--source-obj",
        context.paths.mesh_first / "ga_front_refit_mesh.obj",
        "--projection-dir",
        context.paths.final_steps[1],
        "--feather-sigma",
        str(context.recipe.dense_front_feather_sigma),
    )


def dense_front_refit(context: TargetPreprocessContext) -> list[str | Path]:
    recipe = context.recipe
    steps = context.paths.final_steps
    return module(
        "emma.preprocessing.tools.fit_target_mesh_texture",
        "--source-path",
        context.inputs.source_scene,
        "--checkpoint",
        context.inputs.source_checkpoint,
        "--texture-obj",
        steps[1] / "dense_front_projection_mesh.obj",
        "--vhap-param",
        context.paths.mesh_first / "ga_front_refit_shape_static.npz",
        "--front-image",
        context.paths.final_front,
        "--output-dir",
        steps[2],
        "--front-id",
        str(recipe.front_id),
        "--front-camera-json",
        context.inputs.front_camera,
        "--ga-timestep",
        str(recipe.ga_timestep),
        "--motion-npz",
        context.paths.source_neutral_motion,
        "--motion-fields",
        recipe.motion_fields,
        "--texture-size",
        str(recipe.texture_size),
        "--texture-update-mask",
        steps[1] / "dense_front_coverage_mask.png",
        "--iters",
        str(recipe.dense_front_refit_iterations),
        "--lr",
        str(recipe.dense_front_refit_lr),
        "--rgb-weight",
        str(recipe.dense_front_refit_rgb_weight),
        "--prior-weight",
        str(recipe.dense_front_refit_prior_weight),
        "--tv-weight",
        str(recipe.dense_front_refit_tv_weight),
        "--save-every",
        "25",
    )


def clean_front_mask(context: TargetPreprocessContext) -> list[str | Path]:
    recipe = context.recipe
    steps = context.paths.final_steps
    return module(
        "emma.preprocessing.tools.build_clean_front_region_mask",
        "--raw-coverage",
        steps[1] / "dense_front_coverage_mask.png",
        "--base-texture",
        steps[2] / "ga_front_refit_texture.png",
        "--source-obj",
        steps[2] / "ga_front_refit_mesh.obj",
        "--uv-masks",
        context.assets.uv_masks,
        "--output-dir",
        steps[4],
        "--min-component-pixels",
        str(recipe.clean_min_component_pixels),
        "--closing-iterations",
        str(recipe.clean_closing_iterations),
        "--opening-iterations",
        str(recipe.clean_opening_iterations),
        "--smooth-sigma",
        str(recipe.clean_smooth_sigma),
        "--smooth-threshold",
        str(recipe.clean_smooth_threshold),
        "--feather-width",
        str(recipe.clean_feather_width),
    )


def inward_release_masks(context: TargetPreprocessContext) -> list[str | Path]:
    recipe = context.recipe
    steps = context.paths.final_steps
    return module(
        "emma.preprocessing.tools.build_inward_release_masks_noeareye",
        "--clean-mask",
        steps[4] / "clean_front_region_mask.png",
        "--outside-update-mask",
        steps[4] / "outside_clean_front_update_mask.png",
        "--base-texture",
        steps[2] / "ga_front_refit_texture.png",
        "--width",
        str(recipe.inward_release_width),
        "--uv-masks",
        context.assets.uv_masks,
        "--exclude-release-keys",
        recipe.inward_release_exclusions,
        "--output-dir",
        steps[5],
    )


def checker_prepare(context: TargetPreprocessContext) -> list[str | Path]:
    recipe = context.recipe
    steps = context.paths.final_steps
    return module(
        "emma.preprocessing.tools.checker_views",
        "prepare-mask",
        "--base-obj",
        steps[2] / "ga_front_refit_mesh.obj",
        "--base-texture",
        steps[2] / "ga_front_refit_texture.png",
        "--update-mask",
        steps[5] / "expanded_checker_update_mask.png",
        "--protect-mask",
        steps[5] / "zero_checker_face_protect_mask.png",
        "--output-dir",
        steps[6],
        "--checker-size",
        str(recipe.checker_size),
        "--checker-dark",
        recipe.checker_dark,
        "--checker-light",
        recipe.checker_light,
    )


def checker_compose(context: TargetPreprocessContext) -> list[str | Path]:
    recipe = context.recipe
    steps = context.paths.final_steps
    return module(
        "emma.preprocessing.tools.checker_views",
        "compose-views",
        "--base-dir",
        steps[3] / "with_front_reference",
        "--mask-render-dir",
        steps[6] / "binary_mask_render_views",
        "--output-dir",
        steps[6] / "overlay_input_views",
        "--style-tone-image",
        context.paths.final_front,
        "--front-id",
        str(recipe.front_id),
        "--checker-size",
        str(recipe.checker_size),
        "--checker-alpha",
        str(recipe.checker_alpha),
        "--checker-dark",
        recipe.checker_dark,
        "--checker-light",
        recipe.checker_light,
        "--outline-width",
        str(recipe.checker_outline_width),
        "--underpaint-alpha",
        str(recipe.checker_underpaint_alpha),
    )


def flux2(
    context: TargetPreprocessContext, *, python: Path = PYTHON, sequential_offload: bool = False
) -> list[str | Path]:
    recipe = context.recipe
    steps = context.paths.final_steps
    return [
        python,
        *(["-m", "emma.preprocessing.tools.flux_sequential"] if sequential_offload else [TOOLS / "flux2_refine_views.py"]),
        "--input-dir",
        steps[6] / "overlay_input_views",
        "--output-dir",
        steps[7],
        "--front-id",
        str(recipe.front_id),
        "--model-id",
        context.assets.flux2_model,
        "--seed",
        str(recipe.flux2_seed(context.plan.case)),
        "--steps",
        str(recipe.flux2_steps),
        "--guidance-scale",
        str(recipe.flux2_guidance_scale),
        "--max-area",
        str(recipe.flux2_max_area),
        "--tile-width",
        str(recipe.flux2_tile_width),
        "--tile-height",
        str(recipe.flux2_tile_height),
        "--padding",
        str(recipe.flux2_padding),
        "--prompt",
        recipe.prompt(context.plan.case),
        "--no-disable-mmap",
        "--worker-load-lock-file",
        context.paths.root / "_locks" / "flux2_model_warmup_global.lock",
    ]


def final_consensus(context: TargetPreprocessContext) -> list[str | Path]:
    recipe = context.recipe
    steps = context.paths.final_steps
    return script(
        TOOLS / "build_uv_consensus_texture.py",
        "--source-path",
        context.inputs.source_scene,
        "--checkpoint",
        context.inputs.source_checkpoint,
        "--aligned-obj",
        steps[2] / "ga_front_refit_mesh.obj",
        "--vhap-param",
        steps[2] / "ga_front_refit_shape_static.npz",
        "--target-dir",
        steps[7] / "refined_views",
        "--output-dir",
        steps[8],
        "--camera-ids",
        recipe.side_camera_ids,
        "--front-id",
        str(recipe.front_id),
        "--front-camera-json",
        context.inputs.front_camera,
        "--ga-timestep",
        str(recipe.ga_timestep),
        "--motion-npz",
        context.paths.source_neutral_motion,
        "--motion-fields",
        recipe.motion_fields,
        "--side-motion-npz",
        context.paths.source_side_motion,
        "--side-motion-fields",
        recipe.motion_fields,
        "--texture-size",
        str(recipe.texture_size),
        "--texture-update-mask",
        steps[5] / "inward_release_consensus_update_w32.png",
        "--texture-update-mask-blur",
        "0.0",
        "--texture-update-mask-min",
        "0.0",
        "--texture-protect-mask",
        steps[5] / "core_clean_front_protect_mask.png",
        "--target-blur",
        str(recipe.consensus_target_blur),
        "--front-target-blur",
        "0.0",
        "--robust-scale",
        str(recipe.consensus_robust_scale),
        "--robust-weight-floor",
        str(recipe.consensus_robust_weight_floor),
        "--variance-scale",
        str(recipe.consensus_variance_scale),
        "--count-confidence-scale",
        "1.0",
        "--min-alpha",
        str(recipe.consensus_min_alpha),
        "--uv-splat-radius",
        str(recipe.consensus_uv_splat_radius),
        "--min-count",
        "1.0",
        "--blend-power",
        str(recipe.consensus_blend_power),
        "--confidence-gain",
        "1.0",
        "--confidence-bias",
        "0.0",
        "--consensus-smooth-sigma",
        "0.0",
        "--consensus-smooth-weight",
        "0.0",
        "--fill-mode",
        "replace",
        "--base-residual-weight",
        "0.0",
        "--consensus-reduction",
        "max_score",
        "--force-observed-replace",
        "--propagate-unobserved-update",
        "--boundary-nearest-width",
        "0",
        "--boundary-nearest-strength",
        "0.0",
        "--save-view-projections",
    )


def inward_review(context: TargetPreprocessContext) -> list[str | Path]:
    steps = context.paths.final_steps
    case = context.plan.case
    return module(
        "emma.preprocessing.tools.make_inward32_sample_review",
        "--sample-label",
        f"{case.identity}/{case.style}/{case.variant} official final texture",
        "--base-texture",
        steps[2] / "ga_front_refit_texture.png",
        "--final-texture",
        steps[8] / "consensus_blended_texture.png",
        "--original-clean-mask",
        steps[4] / "clean_front_region_mask.png",
        "--core-protect-mask",
        steps[5] / "core_clean_front_protect_mask.png",
        "--released-band-mask",
        steps[5] / "released_clean_boundary_band.png",
        "--uv-masks",
        context.assets.uv_masks,
        "--mask-review",
        steps[5] / "inward_release_mask_review.png",
        "--checker-sheet",
        steps[6] / "overlay_input_views" / "checker_mask_input_contact_sheet.png",
        "--flux-compare",
        steps[7] / "before_after_contact.png",
        "--base-render-dir",
        steps[3] / "actual_mesh",
        "--final-render-dir",
        steps[9],
        "--output-dir",
        steps[10],
    )


def pipeline_review(context: TargetPreprocessContext) -> list[str | Path]:
    steps = context.paths.final_steps
    case = context.plan.case
    pairs: tuple[tuple[str, str, Path], ...] = (
        ("00", "fresh aligned frontal target", steps[0] / "00000_00.png"),
        ("01", "dense single-front UV projection", steps[1] / "uv_consensus_review_panel.png"),
        ("02", "dense coverage and inward feather", steps[1] / "dense_front_coverage_overlay.png"),
        ("03", "no-semantic front refit i100", steps[2] / "front_refit_compare.png"),
        ("04", "base actual-texture 17-view", steps[3] / "actual_mesh" / "mesh_render_contact_sheet.png"),
        ("05", "solid clean frontal region", steps[4] / "clean_front_region_uv_review.png"),
        ("06", "inward32; clean ears/eyeballs locked", steps[5] / "inward_release_mask_review.png"),
        ("07", "checker input, semantic protector off", steps[6] / "overlay_input_views" / "checker_mask_input_contact_sheet.png"),
        ("08", "Flux2 before and after", steps[7] / "before_after_contact.png"),
        ("09", "weighted consensus including front vote", steps[8] / "uv_consensus_review_panel.png"),
        ("10", "final actual-texture 17-view", steps[9] / "mesh_render_contact_sheet.png"),
        ("11", "base versus final UV texture", steps[10] / "texture_base_vs_inward32.png"),
    )
    command: list[str | Path] = module(
        "emma.preprocessing.tools.make_final_pipeline_step_review",
        "--sample",
        f"{case.identity}/{case.style}/{case.variant}",
        "--output-dir",
        steps[10],
    )
    for number, label, path in pairs:
        command.extend(("--step", number, label, path))
    return command


__all__ = [
    "checker_compose",
    "checker_prepare",
    "clean_front_mask",
    "dense_front_projection",
    "dense_front_refit",
    "depth_normal",
    "final_consensus",
    "flux2",
    "inward_release_masks",
    "inward_review",
    "landmark_align",
    "mesh_first",
    "neutralize_side_motion",
    "prepare_dense_front",
    "pipeline_review",
    "render_check",
    "render_mesh",
    "reuse_aligned_check",
    "silhouette_align",
    "source_init",
    "vhap",
    "warp_depth_normal",
]
