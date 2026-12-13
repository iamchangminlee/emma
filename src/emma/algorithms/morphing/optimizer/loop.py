"""Fit a FLAME-bound avatar in the neutral state. Held-out motion is applied at export."""

from pathlib import Path
from typing import NamedTuple

import torch

from emma.algorithms.morphing.objectives.human_distribution import DistributionPrior, load_source_priors
from emma.algorithms.morphing.objectives.mesh_constraints import (
    accumulate_disconnected_mass,
    cap_disconnected_opacity,
    disconnected_opacity_due,
)
from emma.algorithms.morphing.objectives.multiview.loss import multiview_mesh_loss
from emma.algorithms.morphing.objectives.photometric import l1_loss, ssim
from emma.algorithms.morphing.objectives.route_gradients import (
    apply_route_gradient_gates, build_route_gradient_gates, load_routes,
)
from emma.algorithms.morphing.objectives.source_anchor import prepare_source_anchor, source_anchor_regularization
from emma.algorithms.morphing.optimizer.parameters import initialize_training, project_hair_to_skin
from emma.algorithms.morphing.optimizer.views.canonical_targets import (
    build_side_targets, frontal_target, source_reference,
)
from emma.rendering.multiview import calibrated_views


class Views(NamedTuple):
    cameras: list
    pose_states: list
    base_state: dict
    portrait: torch.Tensor
    side_targets: list


def prepare_views(ga, args, dataset, opt, pipe, scene, gaussians, routes):
    items = calibrated_views(scene, args)
    cameras = [item[1] for item in items]
    portrait = frontal_target(args.front_image, cameras[0])
    states, base = ga.precompute_mv_pose_mesh_states(gaussians, items, args.ga_timestep)
    source = None
    if args.canonical_mvc_source_alpha_floor_weight > 0:
        source = source_reference(dataset, opt, scene, args.source_checkpoint)
    targets = build_side_targets(ga, gaussians, items, states, base, pipe, args, routes, source)
    gaussians.select_mesh_by_timestep(args.ga_timestep)
    return Views(cameras, states, base, portrait, targets)


def multiview_loss(ga, args, gaussians, pipe, background, views, order, lambda_dssim, disconnected_mass):
    """Supervise the front with the portrait and the sides with the textured mesh."""
    total = None
    feature_terms = []
    for index in order:
        camera = views.cameras[index]
        ga.apply_cached_flame_mesh_state(gaussians, views.pose_states[index])
        package = ga.render(camera, gaussians, pipe, background)
        rgb = package["render"]
        if index == 0:
            target = views.portrait.to(rgb)
            photo = l1_loss(rgb, target) * (1.0 - lambda_dssim)
            photo += (1.0 - ssim(rgb, target)) * lambda_dssim
            loss = args.canonical_mvc_front_photo_weight * photo
        else:
            target = views.side_targets[index]
            if disconnected_mass is not None:
                accumulate_disconnected_mass(package, target.mesh, disconnected_mass, args)
            loss, sh0_loss = multiview_mesh_loss(rgb, camera, gaussians, pipe, target, args)
            if sh0_loss is not None:
                feature_terms.append(sh0_loss)
        total = loss if total is None else total + loss
        ga.apply_cached_flame_mesh_state(gaussians, views.base_state)
    side_rgb = torch.stack(feature_terms).sum() / len(order) if feature_terms else None
    return total / len(order), side_rgb


def regularize(args, gaussians, total, anchor, distribution):
    """Add Gaussian-level losses before editability modulates the gradients."""
    if anchor is not None:
        penalty = source_anchor_regularization(gaussians, anchor, args)
        if penalty is not None:
            total = total + penalty
    if distribution is not None:
        penalty = distribution.loss(gaussians, args)
        if penalty is not None:
            total = total + penalty
    return total


def update_gaussians(ga, args, gaussians, gates, disconnected_mass, total, side_rgb):
    # A new side-view loss may share the render graph with the SH0-only color objective.
    # Restrict the latter's backward pass to SH0 and accumulate both before gating.
    if side_rgb is not None:
        torch.autograd.backward(side_rgb, inputs=(gaussians._features_dc,), retain_graph=True)
    total.backward()
    apply_route_gradient_gates(gaussians, gates)
    ga.sanitize_gaussian_grads_and_params(gaussians, args, phase="pre_step")
    with torch.no_grad():
        gaussians.optimizer.step()
        if disconnected_mass is not None:
            cap_disconnected_opacity(gaussians, disconnected_mass, gates, args)
        ga.sanitize_gaussian_grads_and_params(gaussians, args, phase="post_step")
        gaussians.optimizer.zero_grad(set_to_none=True)


def main_opt(ga, args, dataset, opt, pipe):
    if not args.skip_animation or not dataset.bind_to_mesh:
        raise ValueError("Fitting requires a FLAME-bound avatar in a single neutral state")
    pipe.fast_skip_unused_render_outputs = True
    gaussians, scene = initialize_training(ga, args, dataset, opt)
    routes = load_routes(args, gaussians)
    if args.stage == "hair-surface":
        project_hair_to_skin(gaussians._xyz, routes["hair2skin"])
    gates = build_route_gradient_gates(routes, args)
    views = prepare_views(ga, args, dataset, opt, pipe, scene, gaussians, routes)
    background = gaussians._xyz.new_ones(3)
    anchor = distribution = None
    if args.stage in ("warmup", "joint"):
        priors = load_source_priors(args.human_distribution_prior_dir, gaussians)
        anchor = prepare_source_anchor(gaussians, args, priors["weight"], routes["geo_edit"])
        distribution = DistributionPrior(gaussians, priors, routes, args)

    view_count = len(views.cameras)
    iterations = args.fit_iterations
    with ga.tqdm(range(1, iterations + 1), desc="EMMA") as progress:
        for iteration in progress:
            gaussians.update_learning_rate(iteration)
            order = torch.randperm(view_count).tolist()
            mass = None
            if disconnected_opacity_due(args, iteration):
                mass = gaussians._xyz.new_zeros(len(gaussians._xyz), dtype=torch.float32)
            total, side_rgb = multiview_loss(
                ga, args, gaussians, pipe, background, views, order, opt.lambda_dssim, mass
            )
            total = regularize(args, gaussians, total, anchor, distribution)
            update_gaussians(ga, args, gaussians, gates, mass, total, side_rgb)
            if iteration % 10 == 0:
                metrics = {"loss": total.detach()}
                if side_rgb is not None:
                    metrics = {"main_loss": total.detach(), "side_rgb_sh0": side_rgb.detach()}
                values = torch.stack([value.reshape(()) for value in metrics.values()]).tolist()
                progress.set_postfix({key: f"{value:.6f}" for key, value in zip(metrics, values)})
            del total, side_rgb

    directory = Path(dataset.model_path) / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    torch.save((gaussians.capture(), iterations), directory / f"chkpnt_mv_anim_gs_conf_{iterations:06d}.pth")
