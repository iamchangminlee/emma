"""Fit the stylized avatar using the external renderer and EMMA's gradient controls.

Only fitting views participate here. Held-out motion is applied at export.
"""

from collections import defaultdict
import os
from pathlib import Path
import time
from typing import NamedTuple

import numpy as np
import torch

from emma.algorithms.morphing.objectives.human_distribution import (
    human_distribution_prior_regularization,
)
from emma.algorithms.morphing.objectives.mesh_constraints import (
    accumulate_runtime_mesh_responsibility,
    apply_runtime_mesh_outside_geometry_contraction,
    init_runtime_mesh_responsibility,
)
from emma.algorithms.morphing.objectives.multiview.loss import (
    _canonical_mvc_report_scalar,
    _materialize_deferred_scalar_lists,
    cache_canonical_mvc_targets_on_device,
    canonical_mvc_monitor_loss,
)
from emma.algorithms.morphing.objectives.multiview.masks import canonical_mvc_target_tensor
from emma.algorithms.morphing.objectives.photometric import (
    canonical_mvc_sh_smooth_regularization,
    l1_loss,
    ssim,
)
from emma.algorithms.morphing.objectives.route_gradients import apply_per_gaussian_route_gradients
from emma.algorithms.morphing.objectives.source_anchor import (
    capture_source_anchor_reference,
    select_source_anchor_edit_signal,
    source_anchor_regularization,
)
from emma.algorithms.morphing.optimizer.parameters import (
    apply_canonical_mvc_schedule,
    apply_gaussian_freeze_flags,
    apply_sh_control_flags,
    create_avatar_gaussians,
)
from emma.algorithms.morphing.optimizer.rig.canonical_geometry import (
    apply_canonical_geometry_to_gaussians,
)
from emma.algorithms.morphing.optimizer.rig.checkpoint import load_checkpoint
from emma.algorithms.morphing.optimizer.rig.pose import (
    apply_cached_flame_mesh_state,
    install_mv_pose_mesh_state_cache,
)
from emma.algorithms.morphing.optimizer.views.cameras import (
    get_target_center,
    pick_reference_scene_camera,
)
from emma.algorithms.morphing.optimizer.views.canonical_targets import (
    precompute_canonical_mvc_targets,
)
from emma.algorithms.morphing.optimizer.views.gaussian_render import render
from emma.algorithms.morphing.optimizer.views.scene_multiview import build_ga_scene_multiview_items
from emma.algorithms.morphing.optimizer.views.source_guidance import (
    build_canonical_mvc_source_alpha_reference,
    build_mv_source_guidance_reference,
)
from emma.algorithms.morphing.optimizer.views.targets import (
    load_static_gaussian_rgb_map,
    load_static_gaussian_scalar_map,
)


class Views(NamedTuple):
    items: list
    pose_states: object
    base_state: object
    targets: object


class Anchors(NamedTuple):
    reference: object
    preserve: object
    geometry: object
    appearance: object
    opacity: object


def initialize_training(ga, args, dataset, opt, pipe):
    if bool(getattr(args, "fast_skip_unused_render_outputs", False)):
        pipe.fast_skip_unused_render_outputs = True
    tb = ga.prepare_output_and_logger(args)
    startup_t0 = time.perf_counter()
    gaussians = create_avatar_gaussians(dataset)
    print(f"[TIMING] create_avatar_gaussians={time.perf_counter() - startup_t0:.3f}s", flush=True)
    scene_t0 = time.perf_counter()
    scene = ga.Scene(dataset, gaussians)
    print(f"[TIMING] scene_init={time.perf_counter() - scene_t0:.3f}s", flush=True)
    setup_t0 = time.perf_counter()
    gaussians.training_setup(opt)
    print(f"[TIMING] training_setup={time.perf_counter() - setup_t0:.3f}s", flush=True)
    checkpoint_t0 = time.perf_counter()
    load_checkpoint(gaussians, opt, args.checkpoint, args.different_data)
    print(f"[TIMING] checkpoint_load={time.perf_counter() - checkpoint_t0:.3f}s", flush=True)
    geometry_t0 = time.perf_counter()
    apply_canonical_geometry_to_gaussians(gaussians, dataset, args)
    print(f"[TIMING] canonical_geometry={time.perf_counter() - geometry_t0:.3f}s", flush=True)
    ga.maybe_rebind_gaussians_once(gaussians, dataset, args)
    initial_support_changes_topology = bool(
        dataset.bind_to_mesh and args.add_character_surface_support and (not args.surface_support_targeted)
    )
    ga.maybe_add_initial_surface_support(gaussians, dataset, args)
    return (tb, gaussians, scene, initial_support_changes_topology)


def prepare_runtime_context(ga, args, dataset, gaussians, initial_support_changes_topology):
    if not initial_support_changes_topology:
        apply_sh_control_flags(gaussians, args)
        apply_gaussian_freeze_flags(gaussians, args)
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    return background


def prepare_views(ga, args, dataset, opt, pipe, scene, gaussians, background):
    """Cache the posed meshes and source references before fitting the target."""
    reference_cam = pick_reference_scene_camera(scene, timestep=0)
    base_timestep = getattr(reference_cam, "timestep", 0) or 0
    get_target_center(gaussians).to(reference_cam.world_view_transform.device)
    mv_items = []
    if not args.skip_mv and str(getattr(args, "mv_camera_source", "vhap")) == "ga_scene":
        (mv_items, ga_mv_selected_timestep) = build_ga_scene_multiview_items(scene, args)
        base_timestep = int(ga_mv_selected_timestep)
        print(f"[INFO] Using GA scene MV cameras; base_timestep set to {base_timestep}")
    mv_items, _ = ga.precompute_mv_validity_masks(mv_items, args)
    ga.apply_selective_sh_rest_reset(gaussians, args)
    source_anchor_refs = None
    if args.use_source_anchor:
        source_anchor_refs = capture_source_anchor_reference(gaussians)
        print(
            f"[INFO] Source-anchor preserve enabled: N={source_anchor_refs.get('xyz', torch.empty(0)).shape[0]}, xyz_w={args.source_anchor_lambda_xyz}, scale_w={args.source_anchor_lambda_scale}, opacity_w={args.source_anchor_lambda_opacity}, opacity_erosion_w={getattr(args, 'source_anchor_opacity_erosion_weight', 0.0)}, edit_gate=({args.source_anchor_edit_floor}, {args.source_anchor_edit_ceil})"
        )
    mv_pose_mesh_states = None
    mv_base_mesh_state = None
    if bool(getattr(args, "cache_mv_pose_mesh_states", False)):
        (mv_pose_mesh_states, mv_base_mesh_state) = ga.precompute_mv_pose_mesh_states(
            gaussians, mv_items, base_timestep
        )
        install_mv_pose_mesh_state_cache(
            gaussians, mv_items, base_timestep, mv_pose_mesh_states, mv_base_mesh_state
        )
    mv_anchor_reference = ga.build_mv_anchor_reference(args, dataset, opt, scene)
    ga.precompute_mv_anchor_residual_gates(
        mv_anchor_reference, mv_items, base_timestep, pipe, background, args
    )
    if args.soap_animation_crop_meta_json:
        ga.load_xnemo_square_crop(args.soap_animation_crop_meta_json)
    if getattr(args, "anim_flame_motion_source_dir", ""):
        ga.load_external_flame_motion_pose_map(
            args.anim_flame_motion_source_dir, args.anim_flame_motion_fields
        )
    # The RouteCore launcher requires --skip_animation for every fitting pass.
    print("[INFO] Animation supervision skipped (--skip_animation)")
    mv_source_guidance_reference = build_mv_source_guidance_reference(args, dataset, opt, scene)
    ga.precompute_mv_mesh_region_masks(gaussians, mv_items, base_timestep, args)
    ga.precompute_mv_source_guidance_targets(
        gaussians,
        mv_items,
        base_timestep,
        pipe,
        background,
        args,
        reference_gaussians=mv_source_guidance_reference,
    )
    canonical_mvc_source_alpha_reference = build_canonical_mvc_source_alpha_reference(
        args, dataset, opt, scene
    )
    if (
        bool(getattr(args, "cache_mv_pose_mesh_states", False))
        and canonical_mvc_source_alpha_reference is not None
        and (getattr(canonical_mvc_source_alpha_reference, "binding", None) is not None)
    ):
        (alpha_states, alpha_base_state) = ga.precompute_mv_pose_mesh_states(
            canonical_mvc_source_alpha_reference, mv_items, base_timestep
        )
        install_mv_pose_mesh_state_cache(
            canonical_mvc_source_alpha_reference, mv_items, base_timestep, alpha_states, alpha_base_state
        )
    canonical_mvc_targets = precompute_canonical_mvc_targets(
        gaussians,
        mv_items,
        base_timestep,
        pipe,
        background,
        args,
        source_alpha_reference_gaussians=canonical_mvc_source_alpha_reference,
    )
    if bool(getattr(args, "canonical_mvc_cache_targets_on_gpu", False)):
        canonical_mvc_targets = cache_canonical_mvc_targets_on_device(
            canonical_mvc_targets, gaussians._xyz.device
        )
    ga.compute_support_visibility_deficit_mask(
        gaussians, mv_items, canonical_mvc_targets, base_timestep, pipe, background, args
    )
    ga.compute_support_footprint_deficit_mask(
        gaussians, mv_items, canonical_mvc_targets, base_timestep, pipe, background, args
    )
    ga.precompute_mv_mesh_depth_targets(gaussians, mv_items, base_timestep, args)
    if gaussians.binding is not None:
        gaussians.select_mesh_by_timestep(base_timestep)
    ga.precompute_mv_semantic_targets(gaussians, mv_items, base_timestep, args)
    return Views(
        mv_items, mv_pose_mesh_states, mv_base_mesh_state, canonical_mvc_targets
    ), source_anchor_refs


def load_route_maps_and_priors(ga, args, gaussians, source_anchor_refs):
    """Read the per-Gaussian controls and optional source distribution prior."""
    source_anchor_preserve_mask = None
    source_anchor_geo_edit_map = None
    source_anchor_app_edit_map = None
    source_anchor_opacity_edit_map = None
    if args.use_source_anchor:
        preserve_path = str(getattr(args, "source_anchor_preserve_map_path", "") or "")
        if preserve_path:
            source_anchor_preserve_mask = load_static_gaussian_scalar_map(
                preserve_path, gaussians, device="cuda", default=0.0, name="source_anchor_human_preserve"
            )
            if source_anchor_preserve_mask is not None:
                print(
                    f"[INFO] Source anchor preserve mask enabled: mean={float(source_anchor_preserve_mask.mean().item()):.3f}, floor={args.source_anchor_preserve_mask_floor}, power={args.source_anchor_preserve_mask_power}"
                )
        for attr, label in (
            ("source_anchor_geo_edit_map_path", "source_anchor_geo_edit"),
            ("source_anchor_app_edit_map_path", "source_anchor_app_edit"),
            ("source_anchor_opacity_edit_map_path", "source_anchor_opacity_edit"),
        ):
            map_path = str(getattr(args, attr, "") or "")
            loaded = load_static_gaussian_scalar_map(
                map_path, gaussians, device="cuda", default=0.0, name=label, require_exact=True
            )
            if attr == "source_anchor_geo_edit_map_path":
                source_anchor_geo_edit_map = loaded
            elif attr == "source_anchor_app_edit_map_path":
                source_anchor_app_edit_map = loaded
            else:
                source_anchor_opacity_edit_map = loaded
            print(
                f"[INFO] {label} map enabled: mean={float(loaded.mean().item()):.3f}, max={float(loaded.max().item()):.3f}"
            )
    human_distribution_maps = None
    if bool(getattr(args, "use_human_distribution_prior", False)):
        prior_dir = Path(str(getattr(args, "human_distribution_prior_dir", "") or ""))

        def _prior_path(explicit, name):
            explicit = str(explicit or "")
            if explicit:
                return explicit
            return str(prior_dir / name) if str(prior_dir) else ""

        human_distribution_maps = {
            "weight": load_static_gaussian_scalar_map(
                _prior_path(
                    getattr(args, "human_distribution_weight_path", ""), "source_distribution_weight.npy"
                ),
                gaussians,
                device="cuda",
                default=0.0,
                name="human_distribution_weight",
            ),
            "geo_edit": load_static_gaussian_scalar_map(
                getattr(args, "human_distribution_geo_edit_map_path", ""),
                gaussians,
                device="cuda",
                default=0.0,
                name="human_distribution_geo_edit",
                require_exact=True,
            ),
            "app_edit": load_static_gaussian_scalar_map(
                getattr(args, "human_distribution_app_edit_map_path", ""),
                gaussians,
                device="cuda",
                default=0.0,
                name="human_distribution_app_edit",
                require_exact=True,
            ),
            "opacity_edit": load_static_gaussian_scalar_map(
                getattr(args, "human_distribution_opacity_edit_map_path", ""),
                gaussians,
                device="cuda",
                default=0.0,
                name="human_distribution_opacity_edit",
                require_exact=True,
            ),
            "color_dev": load_static_gaussian_scalar_map(
                _prior_path(
                    getattr(args, "human_distribution_source_color_dev_path", ""), "source_color_dev.npy"
                ),
                gaussians,
                device="cuda",
                default=0.0,
                name="human_distribution_source_color_dev",
            ),
            "opacity": load_static_gaussian_scalar_map(
                _prior_path(
                    getattr(args, "human_distribution_source_opacity_path", ""), "source_opacity.npy"
                ),
                gaussians,
                device="cuda",
                default=0.0,
                name="human_distribution_source_opacity",
            ),
            "log_scale": load_static_gaussian_scalar_map(
                _prior_path(
                    getattr(args, "human_distribution_source_log_scale_path", ""), "source_log_scale.npy"
                ),
                gaussians,
                device="cuda",
                default=-12.0,
                name="human_distribution_source_log_scale",
                value_range=None,
            ),
            "log_scale_axes": load_static_gaussian_rgb_map(
                _prior_path("", "source_log_scale_axes.npy"),
                gaussians,
                device="cuda",
                default=-12.0,
                name="human_distribution_source_log_scale_axes",
                value_range=None,
            ),
            "xyz_face_residual": load_static_gaussian_rgb_map(
                _prior_path("", "source_xyz_face_residual.npy"),
                gaussians,
                device="cuda",
                default=0.0,
                name="human_distribution_source_xyz_face_residual",
                value_range=None,
            ),
            "bright_low_op": load_static_gaussian_scalar_map(
                _prior_path(
                    getattr(args, "human_distribution_source_bright_low_op_path", ""),
                    "source_bright_low_op_risk.npy",
                ),
                gaussians,
                device="cuda",
                default=0.0,
                name="human_distribution_source_bright_low_op",
            ),
            "gray_low_op": load_static_gaussian_scalar_map(
                _prior_path(
                    getattr(args, "human_distribution_source_gray_low_op_path", ""),
                    "source_gray_low_op_risk.npy",
                ),
                gaussians,
                device="cuda",
                default=0.0,
                name="human_distribution_source_gray_low_op",
            ),
            "color_weight": load_static_gaussian_scalar_map(
                _prior_path("", "source_distribution_color_weight.npy"),
                gaussians,
                device="cuda",
                default=0.0,
                name="human_distribution_color_weight",
            ),
            "opacity_weight": load_static_gaussian_scalar_map(
                _prior_path("", "source_distribution_opacity_weight.npy"),
                gaussians,
                device="cuda",
                default=0.0,
                name="human_distribution_opacity_weight",
            ),
            "scale_weight": load_static_gaussian_scalar_map(
                _prior_path("", "source_distribution_scale_weight.npy"),
                gaussians,
                device="cuda",
                default=0.0,
                name="human_distribution_scale_weight",
            ),
            "risk_weight": load_static_gaussian_scalar_map(
                _prior_path("", "source_distribution_risk_weight.npy"),
                gaussians,
                device="cuda",
                default=0.0,
                name="human_distribution_risk_weight",
            ),
        }
        active = human_distribution_maps.get("weight")
        active_frac = float((active > 1e-06).float().mean().item()) if active is not None else 0.0
        print(
            f"[INFO] Human Gaussian distribution prior enabled: active_frac={active_frac:.4f}, color={args.human_distribution_color_dev_weight}, opacity={args.human_distribution_opacity_floor_weight}, scale={args.human_distribution_scale_cap_weight}, gray={args.human_distribution_gray_low_op_weight}"
        )
    anchors = Anchors(
        source_anchor_refs,
        source_anchor_preserve_mask,
        source_anchor_geo_edit_map,
        source_anchor_app_edit_map,
        source_anchor_opacity_edit_map,
    )
    return anchors, human_distribution_maps


def prepare_iteration_batch(ga, it, args, gaussians, mv_items):
    gaussians.update_learning_rate(it)
    apply_canonical_mvc_schedule(gaussians, args, it)
    gaussians.optimizer.zero_grad(set_to_none=True)
    mv_order = torch.randperm(len(mv_items)).tolist()
    if args.view_batch_size > 0:
        mv_order = mv_order[: min(args.view_batch_size, len(mv_order))]
    return mv_order


def multiview_loss(
    ga, args, it, gaussians, pipe, background, views, mv_order, lambda_dssim, runtime_mesh_state, stats
):
    """Accumulate in sampled view order. Keep mesh-only feature gradients separate."""
    total = None
    mesh_feature_terms = []
    densify_pkgs = []
    for idx in mv_order:
        _, cam, gt, _, conf = views.items[idx]
        if views.pose_states is not None:
            apply_cached_flame_mesh_state(gaussians, views.pose_states[idx])
        pkg = render(cam, gaussians, pipe, background)
        densify_pkgs.append(pkg)
        out = pkg["render"]
        target_t = gt.to(out.device, out.dtype)
        canonical_mvc_target = None
        canonical_mvc_front_view = False
        if (
            views.targets is not None
            and idx < len(views.targets)
            and (it >= int(getattr(args, "canonical_mvc_start_iter", 1)))
        ):
            canonical_mvc_target = views.targets[idx]
            canonical_mvc_front_view = bool(canonical_mvc_target.get("is_front", False))
        skip_zero_photo_prep = (
            bool(getattr(args, "fast_skip_zero_weight_prep", False))
            and canonical_mvc_target is not None
            and (not canonical_mvc_front_view)
            and (float(getattr(args, "canonical_mvc_side_photo_weight", 0.0)) == 0.0)
        )
        if not (args.use_mv_conf and conf is not None):
            if skip_zero_photo_prep:
                loss = out.sum() * 0.0
            else:
                loss = l1_loss(out, target_t) * (1.0 - lambda_dssim)
            if not skip_zero_photo_prep and args.mv_ssim_weight > 0:
                loss += (1.0 - ssim(out, target_t)) * lambda_dssim * float(args.mv_ssim_weight)
        if canonical_mvc_target is not None:
            photo_weight = (
                float(getattr(args, "canonical_mvc_front_photo_weight", 1.0))
                if canonical_mvc_front_view
                else float(getattr(args, "canonical_mvc_side_photo_weight", 0.0))
            )
            loss = loss * photo_weight
            if canonical_mvc_front_view:
                stats["front"].append(float(loss.detach().item()))
                canonical_mvc_target_tensor(canonical_mvc_target, "front_focus", out, mode="bilinear")
            monitor_active = not canonical_mvc_front_view or bool(
                getattr(args, "canonical_mvc_monitor_front", False)
            )
            if monitor_active:
                accumulate_runtime_mesh_responsibility(
                    pkg, canonical_mvc_target, out, runtime_mesh_state, args
                )
                (mvc_reg, mvc_stats) = canonical_mvc_monitor_loss(
                    out, pkg, cam, gaussians, pipe, canonical_mvc_target, args, gs_human_preserve=None
                )
                mesh_rgb_term = mvc_stats.get("_mesh_rgb_term") if mvc_stats else None
                features_only = bool(getattr(args, "canonical_mvc_mesh_rgb_features_only", False))
                if mesh_rgb_term is not None:
                    if features_only and mvc_reg is not None:
                        mvc_reg = mvc_reg - mesh_rgb_term
                    if features_only:
                        mesh_feature_terms.append(mesh_rgb_term)
                if mvc_reg is not None:
                    loss = loss + mvc_reg
                    stats["monitor"].append(
                        _canonical_mvc_report_scalar(
                            mvc_reg, bool(getattr(args, "fast_defer_monitor_stats", False))
                        )
                    )
                if mvc_stats:
                    for key in (
                        "mesh_rgb",
                        "mesh_sil",
                        "mesh_outside",
                        "mesh_outside_mask",
                        "source_alpha_floor",
                    ):
                        if key in mvc_stats:
                            stats[key].append(mvc_stats[key])
        if gaussians.binding is not None:
            ga.surface_attachment_loss(gaussians, pkg["visibility_filter"], None, None, None, args, it)
        loss_weight = 1.0 if canonical_mvc_target is not None else float(args.mv_loss_weight)
        loss = loss * loss_weight
        total = loss if total is None else total + loss
        if (
            bool(getattr(args, "fast_preserve_pose_cache_restore", False))
            and views.pose_states is not None
            and (views.base_state is not None)
        ):
            apply_cached_flame_mesh_state(gaussians, views.base_state)
    if views.base_state is not None:
        apply_cached_flame_mesh_state(gaussians, views.base_state)
    denom = max(1, len(mv_order))
    return total / float(denom), mesh_feature_terms, densify_pkgs


def regularize(ga, args, it, gaussians, total, runtime_mesh_state, anchors, human_distribution_maps, stats):
    """Add source and distribution penalties in the original summation order."""
    ga.runtime_mesh_responsibility_regularization(gaussians, runtime_mesh_state, args)
    if args.use_source_anchor and anchors.reference is not None:
        source_anchor_signal = select_source_anchor_edit_signal(
            None, None, args, device=gaussians.get_xyz.device
        )
        (src_reg, src_stats) = source_anchor_regularization(
            gaussians,
            anchors.reference,
            source_anchor_signal,
            args,
            persistent_score=None,
            persistent_obs=None,
            preserve_mask=anchors.preserve,
            geo_edit_signal=anchors.geometry,
            app_edit_signal=anchors.appearance,
            opacity_edit_signal=anchors.opacity,
        )
        if src_reg is not None:
            total = total + src_reg
            stats["source_anchor"].append(float(src_stats.get("loss", 0.0)))
            stats["source_anchor_preserve"].append(float(src_stats.get("preserve_mean", 0.0)))
            stats["source_anchor_edit"].append(float(src_stats.get("edit_mean", 0.0)))
            stats["source_anchor_high"].append(float(src_stats.get("edit_high", 0.0)))
            if "preserve_gate" in src_stats:
                stats["source_anchor_preserve_gate"].append(float(src_stats.get("preserve_gate", 0.0)))
            stats["source_anchor_boundary_release"].append(float(src_stats.get("boundary_release", 0.0)))
    if args.use_human_distribution_prior and it >= 1:
        (human_dist_reg, human_dist_stats) = human_distribution_prior_regularization(
            gaussians, human_distribution_maps, args
        )
        if human_dist_reg is not None:
            total = total + human_dist_reg
            stats["human_dist"].append(float(human_dist_stats.get("loss", 0.0)))
            if "color_dev" in human_dist_stats:
                stats["human_dist_color"].append(float(human_dist_stats.get("color_dev", 0.0)))
            if "opacity_floor" in human_dist_stats:
                stats["human_dist_opacity"].append(float(human_dist_stats.get("opacity_floor", 0.0)))
            if "scale_cap" in human_dist_stats:
                stats["human_dist_scale"].append(float(human_dist_stats.get("scale_cap", 0.0)))
            if "xyz_residual" in human_dist_stats:
                stats["human_dist_xyz"].append(float(human_dist_stats.get("xyz_residual", 0.0)))
            moment_sum = 0.0
            moment_count = 0
            for _k in ("residual_moment", "opacity_moment", "scale_moment", "risk_moment"):
                if _k in human_dist_stats:
                    moment_sum += float(human_dist_stats.get(_k, 0.0))
                    moment_count += 1
            if moment_count > 0:
                stats["human_dist_moment"].append(moment_sum / float(moment_count))
    # Preserve external hooks in order. Their return values do not enter the objective.
    ga.source_transition_collapse_regularization(gaussians, None, args)
    ga.mesh_surface_anchor_regularization(gaussians, None, args)
    ga.splat_transport_regularization(gaussians, args)
    canonical_mvc_sh_smooth_regularization(gaussians, args)
    ga.support_splat_surface_regularization(gaussians, args)
    ga.existing_footprint_deficit_regularization(gaussians, None, args)
    ga.selective_app_uv_color_regularization(gaussians, args)
    ga.selective_app_rgb_range_regularization(gaussians, args)
    ga.selective_app_family_detail_regularization(gaussians, args)
    return total


def update_gaussians(
    ga,
    args,
    it,
    gaussians,
    scene,
    opt,
    anchors,
    runtime_mesh_state,
    total,
    mesh_feature_terms,
    denom,
    densify_pkgs,
):
    """Backpropagate, route gradients by editability, then update and constrain the splats."""
    mesh_feature_grad = None
    if bool(getattr(args, "canonical_mvc_mesh_rgb_features_only", False)) and mesh_feature_terms:
        mesh_feature_total = torch.stack(mesh_feature_terms).sum() / float(denom)
        mesh_feature_grad = torch.autograd.grad(
            mesh_feature_total, gaussians._features_dc, retain_graph=True, allow_unused=True
        )[0]
    total.backward()
    if bool(getattr(args, "canonical_mvc_mesh_rgb_features_only", False)) and mesh_feature_grad is not None:
        if gaussians._features_dc.grad is not None:
            gaussians._features_dc.grad.add_(mesh_feature_grad.detach())
    ga.apply_support_splat_gradient_boost(gaussians, args, it)
    ga.freeze_source_opacity_gradients(
        gaussians, anchors.reference, None, args, it, opacity_edit_signal=anchors.opacity
    )
    ga.apply_gaussian_update_mask(gaussians, args, it)
    apply_per_gaussian_route_gradients(gaussians, args, it)
    ga.sanitize_gaussian_grads_and_params(gaussians, args, phase="pre_step")
    with torch.no_grad():
        ga.run_densification_step(gaussians, scene, opt, args, it, densify_pkgs)
        gaussians.optimizer.step()
        outside_geometry_stats = apply_runtime_mesh_outside_geometry_contraction(
            gaussians, runtime_mesh_state, args, it
        )
        if outside_geometry_stats is not None and (
            outside_geometry_stats["count"] > 0
            or outside_geometry_stats.get("fallback_count", 0) > 0
            or outside_geometry_stats.get("disconnected_count", 0) > 0
            or (it % 100 == 0)
        ):
            print(
                f"[RUNTIME_MESH_OUTSIDE_GEOMETRY][{it:06d}] count={outside_geometry_stats['count']} src_pres={outside_geometry_stats.get('src_pres_count', 0)} fallback={outside_geometry_stats.get('fallback_count', 0)} disconnected={outside_geometry_stats.get('disconnected_count', 0)} ratio={outside_geometry_stats['mean_ratio']:.3f} local_xyz={outside_geometry_stats['mean_xyz_before']:.4f}->{outside_geometry_stats['mean_xyz_after']:.4f}"
            )
        ga.apply_runtime_mesh_outside_opacity_cap(gaussians, runtime_mesh_state, args, it)
        ga.apply_selective_app_split(gaussians, args, it, None, runtime_radius=None)
        ga.apply_selective_app_lineage_opacity_cap(gaussians, args)
        ga.sanitize_gaussian_grads_and_params(gaussians, args, phase="post_step")
        ga.clamp_source_opacity_floor(
            gaussians, anchors.reference, None, args, it, opacity_edit_signal=anchors.opacity
        )
        gaussians.optimizer.zero_grad(set_to_none=True)


def report_iteration(ga, args, it, stats, total, ema, mv_count, pbar, tb):
    """Collect diagnostics only after the optimizer and all post-step controls."""
    if bool(getattr(args, "fast_defer_monitor_stats", False)):
        _materialize_deferred_scalar_lists(
            stats[key]
            for key in (
                "monitor",
                "mesh_rgb",
                "mesh_sil",
                "mesh_outside",
                "mesh_outside_mask",
                "source_alpha_floor",
            )
        )
    loss_val = float(total.detach().item())
    ema = 0.4 * loss_val + 0.6 * ema
    if it % 10 == 0:
        postfix = {"loss": f"{ema:.6f}", "mv": mv_count, "ts": 0}
        if args.use_source_anchor and stats["source_anchor"]:
            postfix["src"] = f"{np.mean(stats['source_anchor']):.5f}"
            postfix["src_w"] = f"{np.mean(stats['source_anchor_preserve']):.3f}"
            postfix["src_e"] = f"{np.mean(stats['source_anchor_edit']):.3f}"
            if stats["source_anchor_preserve_gate"]:
                postfix["src_pg"] = f"{np.mean(stats['source_anchor_preserve_gate']):.3f}"
            if stats["source_anchor_boundary_release"]:
                postfix["src_rel"] = f"{np.mean(stats['source_anchor_boundary_release']):.4f}"
        if args.use_human_distribution_prior and stats["human_dist"]:
            postfix["hdist"] = f"{np.mean(stats['human_dist']):.5f}"
            if stats["human_dist_color"]:
                postfix["hd_c"] = f"{np.mean(stats['human_dist_color']):.4f}"
            if stats["human_dist_opacity"]:
                postfix["hd_o"] = f"{np.mean(stats['human_dist_opacity']):.4f}"
            if stats["human_dist_scale"]:
                postfix["hd_s"] = f"{np.mean(stats['human_dist_scale']):.4f}"
            if stats["human_dist_xyz"]:
                postfix["hd_x"] = f"{np.mean(stats['human_dist_xyz']):.4f}"
            if stats["human_dist_moment"]:
                postfix["hd_m"] = f"{np.mean(stats['human_dist_moment']):.4f}"
        if args.use_canonical_mvc:
            if stats["front"]:
                postfix["cmvc_f"] = f"{np.mean(stats['front']):.5f}"
            if stats["monitor"]:
                postfix["cmvc_m"] = f"{np.mean(stats['monitor']):.5f}"
            if stats["mesh_rgb"]:
                postfix["cmvc_mrgb"] = f"{np.mean(stats['mesh_rgb']):.3f}"
            if stats["mesh_sil"]:
                postfix["cmvc_msil"] = f"{np.mean(stats['mesh_sil']):.3f}"
            if stats["mesh_outside"]:
                postfix["cmvc_out"] = f"{np.mean(stats['mesh_outside']):.3f}"
            if stats["source_alpha_floor"]:
                postfix["cmvc_saf"] = f"{np.mean(stats['source_alpha_floor']):.5f}"
        pbar.set_postfix(postfix)
    pbar.update(1)
    if tb:
        tb.add_scalar("train/loss", loss_val, it)
        tb.add_scalar("train/ema", ema, it)
        if args.use_canonical_mvc:
            if stats["front"]:
                tb.add_scalar("canonical_mvc/front_photo", float(np.mean(stats["front"])), it)
            if stats["monitor"]:
                tb.add_scalar("canonical_mvc/monitor_loss", float(np.mean(stats["monitor"])), it)
            if stats["mesh_rgb"]:
                tb.add_scalar("canonical_mvc/mesh_rgb", float(np.mean(stats["mesh_rgb"])), it)
        if args.use_source_anchor and stats["source_anchor"]:
            tb.add_scalar("source_anchor/loss", float(np.mean(stats["source_anchor"])), it)
            tb.add_scalar(
                "source_anchor/preserve_mean", float(np.mean(stats["source_anchor_preserve"])), it
            )
            tb.add_scalar("source_anchor/edit_mean", float(np.mean(stats["source_anchor_edit"])), it)
            tb.add_scalar("source_anchor/edit_high", float(np.mean(stats["source_anchor_high"])), it)
            if stats["source_anchor_preserve_gate"]:
                tb.add_scalar(
                    "source_anchor/preserve_gate", float(np.mean(stats["source_anchor_preserve_gate"])), it
                )
            if stats["source_anchor_boundary_release"]:
                tb.add_scalar(
                    "source_anchor/boundary_release",
                    float(np.mean(stats["source_anchor_boundary_release"])),
                    it,
                )
    for name, enabled, interval, keys in (
        (
            "CANON_MVC",
            args.use_canonical_mvc,
            "canonical_mvc_log_interval",
            ("front", "monitor", "mesh_rgb", "mesh_sil", "mesh_outside", "source_alpha_floor"),
        ),
        (
            "SOURCE_ANCHOR",
            args.use_source_anchor,
            "source_anchor_log_interval",
            (
                "source_anchor",
                "source_anchor_preserve",
                "source_anchor_edit",
                "source_anchor_high",
                "source_anchor_preserve_gate",
                "source_anchor_boundary_release",
            ),
        ),
        (
            "HUMAN_DIST",
            args.use_human_distribution_prior,
            "human_distribution_log_interval",
            (
                "human_dist",
                "human_dist_color",
                "human_dist_opacity",
                "human_dist_scale",
                "human_dist_xyz",
                "human_dist_moment",
            ),
        ),
    ):
        if enabled and (it % getattr(args, interval) == 0 or it == args.soap_iterations):
            values = " ".join(f"{key}={np.mean(stats[key]):.6f}" for key in keys if stats[key])
            print(f"[{name}][{it:06d}] {values}")
    return ema


def run_optimization_iterations(
    ga, args, opt, pipe, gaussians, scene, background, views, anchors, human_distribution_maps, ckpt_dir, tb
):
    """One update per sampled batch, followed by reporting and checkpointing."""
    ema = 0.0
    pbar = ga.tqdm(range(1, args.soap_iterations + 1), desc="EMMA")
    for it in range(1, args.soap_iterations + 1):
        mv_order = prepare_iteration_batch(ga, it, args, gaussians, views.items)
        stats = defaultdict(list)
        runtime_mesh_state = init_runtime_mesh_responsibility(gaussians, args, it)
        total, mesh_feature_terms, densify_pkgs = multiview_loss(
            ga,
            args,
            it,
            gaussians,
            pipe,
            background,
            views,
            mv_order,
            opt.lambda_dssim,
            runtime_mesh_state,
            stats,
        )
        total = regularize(
            ga, args, it, gaussians, total, runtime_mesh_state, anchors, human_distribution_maps, stats
        )
        update_gaussians(
            ga,
            args,
            it,
            gaussians,
            scene,
            opt,
            anchors,
            runtime_mesh_state,
            total,
            mesh_feature_terms,
            max(1, len(mv_order)),
            densify_pkgs,
        )
        with torch.no_grad():
            ema = report_iteration(ga, args, it, stats, total, ema, len(mv_order), pbar, tb)
            if it % args.save_interval == 0 or it == args.soap_iterations:
                scene.save(it)
                torch.save(
                    (gaussians.capture(), it),
                    os.path.join(ckpt_dir, f"chkpnt_mv_anim_gs_conf_{it:06d}.pth"),
                )
    pbar.close()
    print("[DONE] Joint optimization complete")


def main_opt(ga, args, dataset, opt, pipe):
    if not args.skip_animation:
        raise ValueError("Held-out animation cannot be used for fitting")
    tb, gaussians, scene, changes_topology = initialize_training(ga, args, dataset, opt, pipe)
    background = prepare_runtime_context(ga, args, dataset, gaussians, changes_topology)
    views, source_anchor_refs = prepare_views(ga, args, dataset, opt, pipe, scene, gaussians, background)
    vis_dir = os.path.join(dataset.model_path, "vis")
    ckpt_dir = os.path.join(dataset.model_path, "checkpoints")
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    anchors, human_distribution_maps = load_route_maps_and_priors(ga, args, gaussians, source_anchor_refs)
    run_optimization_iterations(
        ga,
        args,
        opt,
        pipe,
        gaussians,
        scene,
        background,
        views,
        anchors,
        human_distribution_maps,
        ckpt_dir,
        tb,
    )
