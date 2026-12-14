"""Side-view mesh supervision and source coverage in the paper optimizer."""

from emma.algorithms.morphing.objectives.multiview.masks import alpha_edge, masked_mean, resize_to_view
from emma.rendering.model import render_gaussian_alpha_map
from emma.algorithms.morphing.objectives.photometric import (
    weighted_image_gradient_loss,
    weighted_l1_loss,
)


def side_view_loss(rgb, alpha, target, args):
    """Only coverage, appearance and silhouette errors depend on the current render."""
    alpha = alpha.clamp(0, 1)
    mesh = target.mesh
    losses = []
    if target.coverage is not None:
        gap = (target.alpha_floor - alpha).clamp(0, 1)
        losses.append(args.canonical_mvc_source_alpha_floor_weight * masked_mean(gap, target.coverage))

    # Visibility weights must not pull geometry toward an appearance match.
    weight = (mesh * alpha.detach()).clamp(0, 1)
    if target.trust is not None:
        weight = (weight * target.trust).clamp(0, 1)
    weight = weight.to(rgb)
    color = weighted_l1_loss(rgb, target.rgb, weight)
    gradient = weighted_image_gradient_loss(rgb, target.rgb, weight)
    appearance = args.canonical_mvc_mesh_rgb_weight * (color + args.canonical_mvc_mesh_rgb_gradient_weight * gradient)
    # During warmup and joint fitting, only the SH0 coefficients receive side RGB.
    sh0_only = args.canonical_mvc_mesh_rgb_features_only
    if not sh0_only:
        losses.append(appearance)

    excess = (alpha - mesh).clamp(0, 1)
    outside = excess.detach() * (1.0 - mesh)
    losses.append(args.canonical_mvc_mesh_outside_weight * masked_mean(excess, outside))
    silhouette = (alpha - mesh).abs().sum() / target.pixel_count
    losses.append(args.canonical_mvc_mesh_sil_weight * silhouette)
    edge_error = (alpha_edge(alpha) - target.edge).abs()
    losses.append(args.canonical_mvc_mesh_edge_weight * masked_mean(edge_error, target.edge))
    return sum(losses), appearance if sh0_only else None


def multiview_mesh_loss(rgb, cam, gaussians, target, args):
    alpha = render_gaussian_alpha_map(gaussians, cam).to(rgb)
    return side_view_loss(rgb, resize_to_view(alpha, rgb.shape[-2:]), target, args)
