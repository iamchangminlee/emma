"""Arguments for the external fitting, rendering and texture tools."""

from __future__ import annotations

from pathlib import Path

from emma.preprocessing.context import TargetPreprocessContext
from emma.runtime.gpu import SCIENTIFIC_RUNTIME


TOOLS = SCIENTIFIC_RUNTIME / "ems4d" / "tools"


def _source(context: TargetPreprocessContext) -> list[str | Path]:
    return [
        "--source-path", context.inputs.source_scene,
        "--checkpoint", context.inputs.source_checkpoint,
    ]


def _calibration(context: TargetPreprocessContext, *, side_views: bool = False) -> list[str | Path]:
    """The fitted front camera and side views use different motion files."""
    recipe = context.recipe
    options = [
        "--front-id", str(recipe.front_id),
        "--front-camera-json", context.inputs.training_camera,
        "--ga-timestep", str(recipe.ga_timestep),
        "--motion-npz", context.paths.source_neutral_motion,
        "--motion-fields", recipe.motion_fields,
    ]
    if side_views:
        options.extend([
            "--side-motion-npz", context.paths.source_side_motion,
            "--side-motion-fields", recipe.motion_fields,
        ])
    return options


def depth_normal(context: TargetPreprocessContext) -> list[str | Path]:
    return [
        "-m", "emma.preprocessing.tools.prepare_depth_normal",
        "--image", context.inputs.selected_target,
        "--out-dir", context.paths.depth_normal,
        "--depth-model", context.assets.depth_model,
        "--dsine-root", context.assets.dsine_root,
        "--dsine-ckpt", context.assets.dsine_checkpoint,
        "--device", "cuda:0",
    ]


def source_init(context: TargetPreprocessContext) -> list[str | Path]:
    return [
        TOOLS / "export_vhap_init_from_ga.py",
        *_source(context),
        "--output-npz", context.paths.source_full_motion,
        "--ga-timestep", str(context.recipe.ga_timestep),
        "--copy-source-motion",
    ]


def vhap(
    context: TargetPreprocessContext, *, python: Path
) -> list[str | Path]:
    recipe = context.recipe
    return [
        context.assets.vhap_runtime / "run_vhap_gptimage2.py",
        "--image", context.inputs.selected_target,
        "--sequence", context.paths.sequence,
        "--tmp-root", context.paths.vhap_tmp,
        "--output-root", context.paths.vhap_track,
        "--result-root", context.paths.vhap_results,
        "--vhap-root", context.assets.vhap_runtime,
        "--python-bin", python,
        "--init-flame-param", context.paths.source_neutral_motion,
        "--depth-map", context.paths.depth_normal / "depth.png",
        "--depth-mask", context.paths.depth_normal / "depth_mask.png",
        "--normal-map", context.paths.depth_normal / "dsine_normal.npy",
        "--use-depth-map",
        "--use-normal-map",
        "--w-photo-depth", str(recipe.depth_weight),
        "--w-photo-normal", str(recipe.normal_weight),
        "--w-reg-offset-lap", str(recipe.vhap_offset_laplacian_weight),
        "--w-reg-offset-rigid", str(recipe.vhap_offset_rigid_weight),
        "--force",
        "--keep-tmp",
    ]


def render_alignment_front(
    context: TargetPreprocessContext, *, textured_obj: Path
) -> list[str | Path]:
    return [
        "-m", "emma.preprocessing.tools.render_alignment_front",
        *_source(context),
        "--vhap-param", context.paths.tracked_parameters,
        "--texture-obj", textured_obj,
        "--output-dir", context.paths.raw_compare,
        "--front-camera-json", context.inputs.training_camera,
        "--ga-timestep", str(context.recipe.ga_timestep),
        "--motion-npz", context.paths.source_neutral_motion,
        "--motion-fields", context.recipe.motion_fields,
    ]


def silhouette_align(context: TargetPreprocessContext) -> list[str | Path]:
    return [
        TOOLS / "align_front_to_mesh.py",
        "--source-image",
        context.paths.tracked_front,
        "--mesh-alpha", context.paths.raw_compare / "bound_mesh_alpha_00.png",
        "--output-dir", context.paths.silhouette_align,
        "--output-name", context.paths.aligned_silhouette.name,
        "--scale-min", "0.84",
        "--scale-max", "1.10",
        "--scale-step", "0.01",
        "--dx-range", "48",
        "--dy-range", "48",
        "--coarse-step", "4",
        "--search-width", "160",
    ]


def landmark_align(context: TargetPreprocessContext) -> list[str | Path]:
    return [
        TOOLS / "align_front_by_landmarks.py",
        "--source-image", context.paths.aligned_silhouette,
        "--target-image", context.paths.raw_compare / "mesh_texture_render_00.png",
        "--output-dir", context.paths.landmark_align,
        "--output-name", context.paths.final_front.name,
        "--backend", "star",
        "--anchor-mode", "stable",
    ]


def landmark_align_saved_source(
    context: TargetPreprocessContext,
) -> list[str | Path]:
    """Use VHAP landmarks when STAR cannot detect the stylized face."""
    paths = context.paths

    return [
        TOOLS / "align_front_from_saved_landmarks.py",
        "--source-image", context.paths.aligned_silhouette,
        "--source-landmarks", paths.landmark_fallback[0],
        "--source-landmark-reference-image", paths.landmark_fallback[1],
        "--source-prealign-summary", context.paths.silhouette_align / "summary.json",
        "--target-image", context.paths.raw_compare / "mesh_texture_render_00.png",
        "--output-dir", context.paths.landmark_align,
        "--output-name", context.paths.final_front.name,
        "--max-mean-error", "15.0",
    ]


def warp_depth_normal(context: TargetPreprocessContext) -> list[str | Path]:
    return [
        TOOLS / "warp_depth_normal_by_alignment.py",
        "--alignment-summary", context.paths.landmark_align / "summary.json",
        "--depth-map", context.paths.depth_normal / "depth.png",
        "--depth-mask", context.paths.depth_normal / "depth_mask.png",
        "--normal-map", context.paths.depth_normal / "dsine_normal.npy",
        "--reference-image", context.paths.final_front,
        "--output-dir", context.paths.aligned_depth_normal,
    ]


def mesh_first(context: TargetPreprocessContext, *, textured_obj: Path) -> list[str | Path]:
    recipe = context.recipe
    return [
        TOOLS / "ga_front_texture_refit.py",
        *_source(context),
        "--texture-obj", textured_obj,
        "--vhap-param", context.paths.tracked_parameters,
        "--front-image", context.paths.final_front,
        "--output-dir", context.paths.mesh_first,
        *_calibration(context),
        "--texture-size", str(recipe.texture_size),
        "--iters", str(recipe.mesh_first_iterations),
        "--lr", str(recipe.mesh_first_lr),
        "--rgb-weight", str(recipe.mesh_first_rgb_weight),
        "--prior-weight", str(recipe.texture_prior_weight),
        "--tv-weight", str(recipe.texture_tv_weight),
        "--optimize-mesh",
        "--freeze-texture",
        "--shape-lr", str(recipe.shape_lr),
        "--static-lr", str(recipe.static_lr),
        "--shape-reg-weight", str(recipe.shape_regularization_weight),
        "--static-reg-weight", str(recipe.static_regularization_weight),
        "--static-smooth-weight", str(recipe.static_smooth_weight),
        "--static-rigid-weight", str(recipe.static_rigid_weight),
        "--max-static-norm", str(recipe.max_static_norm),
        "--target-alpha-weight", str(recipe.mesh_first_alpha_weight),
        "--target-alpha-thr", "0.04",
        "--depth-map", context.paths.aligned_depth_normal / "depth.png",
        "--depth-mask", context.paths.aligned_depth_normal / "depth_mask.png",
        "--normal-map", context.paths.aligned_depth_normal / "dsine_normal.npy",
        "--depth-weight", str(recipe.depth_weight),
        "--normal-weight", str(recipe.normal_weight),
        "--depth-loss-mode", "l1",
        "--save-every", "50",
    ]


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
    return [
        TOOLS / "render_mesh_views.py",
        *_source(context),
        "--aligned-obj", aligned_obj,
        "--vhap-param", target_param,
        "--texture-obj", texture_obj,
        "--front-image", context.paths.final_front,
        "--output-dir", output_dir,
        "--camera-ids", recipe.side_camera_ids,
        *_calibration(context, side_views=True),
        flag,
        "--spp", "1",
        "--expected-view-count", "17",
    ]


def dense_front_projection(context: TargetPreprocessContext) -> list[str | Path]:
    paths = context.paths
    recipe = context.recipe
    return [
        TOOLS / "build_uv_consensus_texture.py",
        *_source(context),
        "--aligned-obj", paths.initial_mesh,
        "--vhap-param", paths.initial_flame,
        "--target-dir", paths.frontal_target,
        "--output-dir", paths.front_projection,
        "--camera-ids", "",
        *_calibration(context),
        "--texture-size", str(recipe.texture_size),
        "--min-alpha", str(recipe.consensus_min_alpha),
        "--uv-splat-radius", str(recipe.consensus_uv_splat_radius),
        "--min-count", "1.0",
        "--consensus-reduction", "mean",
        "--force-observed-replace",
    ]


def dense_front_refit(context: TargetPreprocessContext) -> list[str | Path]:
    recipe = context.recipe
    paths = context.paths
    return [
        TOOLS / "ga_front_texture_refit.py",
        *_source(context),
        "--texture-obj", paths.dense_front_mesh,
        "--vhap-param", paths.initial_flame,
        "--front-image", context.paths.final_front,
        "--output-dir", paths.front_refit,
        *_calibration(context),
        "--texture-size", str(recipe.texture_size),
        "--texture-update-mask", paths.front_projection_coverage,
        "--iters", str(recipe.dense_front_refit_iterations),
        "--lr", str(recipe.dense_front_refit_lr),
        "--rgb-weight", str(recipe.dense_front_refit_rgb_weight),
        "--prior-weight", str(recipe.dense_front_refit_prior_weight),
        "--tv-weight", str(recipe.dense_front_refit_tv_weight),
        "--save-every", "25",
    ]


def flux2(
    context: TargetPreprocessContext, *, offload: str = "model"
) -> list[str | Path]:
    recipe = context.recipe
    paths = context.paths
    return [
        "-m", "emma.preprocessing.texture_completion",
        "--offload", offload,
        "--input-dir", paths.checker_views,
        "--output-dir", paths.completion,
        "--front-id", str(recipe.front_id),
        "--model-id", context.assets.flux2_model,
        "--seed", str(recipe.flux2_default_seed),
        "--steps", str(recipe.flux2_steps),
        "--guidance-scale", str(recipe.flux2_guidance_scale),
        "--max-area", str(recipe.flux2_max_area),
        "--tile-width", str(recipe.flux2_tile_width),
        "--tile-height", str(recipe.flux2_tile_height),
        "--padding", str(recipe.flux2_padding),
        "--prompt", recipe.prompt(context.plan.case),
        "--no-disable-mmap",
        "--load-lock", context.paths.root / "_locks" / "flux2_model_warmup_global.lock",
    ]


def final_consensus(context: TargetPreprocessContext) -> list[str | Path]:
    recipe = context.recipe
    paths = context.paths
    return [
        TOOLS / "build_uv_consensus_texture.py",
        *_source(context),
        "--aligned-obj", paths.front_refit_mesh,
        "--vhap-param", paths.final_param,
        "--target-dir", paths.completed_views,
        "--output-dir", paths.consensus,
        "--camera-ids", recipe.side_camera_ids,
        *_calibration(context, side_views=True),
        "--texture-size", str(recipe.texture_size),
        "--texture-update-mask", paths.consensus_update_mask,
        "--texture-protect-mask", paths.protect_mask,
        "--target-blur", str(recipe.consensus_target_blur),
        "--robust-scale", str(recipe.consensus_robust_scale),
        "--robust-weight-floor", str(recipe.consensus_robust_weight_floor),
        "--variance-scale", str(recipe.consensus_variance_scale),
        "--count-confidence-scale", "1.0",
        "--min-alpha", str(recipe.consensus_min_alpha),
        "--uv-splat-radius", str(recipe.consensus_uv_splat_radius),
        "--min-count", "1.0",
        "--blend-power", str(recipe.consensus_blend_power),
        "--confidence-gain", "1.0",
        "--confidence-bias", "0.0",
        "--fill-mode", "replace",
        "--consensus-reduction", "max_score",
        "--force-observed-replace",
        "--propagate-unobserved-update",
    ]
