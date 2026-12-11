"""Fit the stylized avatar using the external renderer and EMMA's gradient controls.

Only fitting views participate here. Held-out motion is applied at export.
"""

import os
from pathlib import Path
from typing import NamedTuple

import torch

from emma.optimization.settings import SOURCE_PRIORS
from emma.algorithms.morphing.objectives.human_distribution import (
    human_distribution_prior_regularization,
)
from emma.algorithms.morphing.objectives.mesh_constraints import (
    accumulate_runtime_mesh_responsibility,
    apply_runtime_mesh_outside_geometry_contraction,
    init_runtime_mesh_responsibility,
)
from emma.algorithms.morphing.objectives.multiview.loss import (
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
    gaussians = create_avatar_gaussians(dataset)
    scene = ga.Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    load_checkpoint(gaussians, opt, args.checkpoint, args.different_data)
    apply_canonical_geometry_to_gaussians(gaussians, dataset, args)
    ga.maybe_rebind_gaussians_once(gaussians, dataset, args)
    initial_support_changes_topology = bool(
        dataset.bind_to_mesh and args.add_character_surface_support and (not args.surface_support_targeted)
    )
    ga.maybe_add_initial_surface_support(gaussians, dataset, args)
    return gaussians, scene, initial_support_changes_topology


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
    # The Optimizer launcher requires --skip_animation for every fitting pass.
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


def load_route_maps_and_priors(args, gaussians, source_anchor_refs):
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
        prior_dir = Path(args.human_distribution_prior_dir)
        human_distribution_maps = {}
        for name, filename in SOURCE_PRIORS.items():
            # Log scales and local residuals are signed. Preserve their full range.
            vector = name in {"log_scale_axes", "xyz_face_residual"}
            load_map = load_static_gaussian_rgb_map if vector else load_static_gaussian_scalar_map
            log_scale = name in {"log_scale", "log_scale_axes"}
            human_distribution_maps[name] = load_map(
                str(prior_dir / filename), gaussians, device="cuda",
                default=-12.0 if log_scale else 0.0, name=name,
                value_range=None if log_scale or vector else (0.0, 1.0),
            )
        for name, path in (
            ("geo_edit", args.human_distribution_geo_edit_map_path),
            ("app_edit", args.human_distribution_app_edit_map_path),
            ("opacity_edit", args.human_distribution_opacity_edit_map_path),
        ):
            human_distribution_maps[name] = load_static_gaussian_scalar_map(
                path, gaussians, device="cuda", default=0.0, name=name, require_exact=True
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
    ga, args, it, gaussians, pipe, background, views, mv_order, lambda_dssim, runtime_mesh_state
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


def regularize(ga, args, it, gaussians, total, runtime_mesh_state, anchors, human_distribution_maps):
    """Add source and distribution penalties in the original summation order."""
    ga.runtime_mesh_responsibility_regularization(gaussians, runtime_mesh_state, args)
    if args.use_source_anchor and anchors.reference is not None:
        source_anchor_signal = select_source_anchor_edit_signal(
            None, None, args, device=gaussians.get_xyz.device
        )
        src_reg, _ = source_anchor_regularization(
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
    if args.use_human_distribution_prior and it >= 1:
        human_dist_reg, _ = human_distribution_prior_regularization(
            gaussians, human_distribution_maps, args
        )
        if human_dist_reg is not None:
            total = total + human_dist_reg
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
        apply_runtime_mesh_outside_geometry_contraction(
            gaussians, runtime_mesh_state, args, it
        )
        ga.apply_runtime_mesh_outside_opacity_cap(gaussians, runtime_mesh_state, args, it)
        ga.apply_selective_app_split(gaussians, args, it, None, runtime_radius=None)
        ga.apply_selective_app_lineage_opacity_cap(gaussians, args)
        ga.sanitize_gaussian_grads_and_params(gaussians, args, phase="post_step")
        ga.clamp_source_opacity_floor(
            gaussians, anchors.reference, None, args, it, opacity_edit_signal=anchors.opacity
        )
        gaussians.optimizer.zero_grad(set_to_none=True)


def run_optimization_iterations(
    ga, args, opt, pipe, gaussians, scene, background, views, anchors, human_distribution_maps, ckpt_dir
):
    """One update per sampled batch, followed by reporting and checkpointing."""
    pbar = ga.tqdm(range(1, args.soap_iterations + 1), desc="EMMA")
    for it in range(1, args.soap_iterations + 1):
        mv_order = prepare_iteration_batch(ga, it, args, gaussians, views.items)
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
        )
        total = regularize(
            ga, args, it, gaussians, total, runtime_mesh_state, anchors, human_distribution_maps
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
            if it % 10 == 0:
                pbar.set_postfix(loss=f"{total.item():.6f}")
                pbar.update(10)
            if it % args.save_interval == 0 or it == args.soap_iterations:
                torch.save(
                    (gaussians.capture(), it),
                    os.path.join(ckpt_dir, f"chkpnt_mv_anim_gs_conf_{it:06d}.pth"),
                )
    pbar.close()
    print("[DONE] Joint optimization complete")


def main_opt(ga, args, dataset, opt, pipe):
    if not args.skip_animation:
        raise ValueError("Held-out animation cannot be used for fitting")
    gaussians, scene, changes_topology = initialize_training(ga, args, dataset, opt, pipe)
    background = prepare_runtime_context(ga, args, dataset, gaussians, changes_topology)
    views, source_anchor_refs = prepare_views(ga, args, dataset, opt, pipe, scene, gaussians, background)
    ckpt_dir = os.path.join(dataset.model_path, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    anchors, human_distribution_maps = load_route_maps_and_priors(args, gaussians, source_anchor_refs)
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
    )
