"""Side-view mesh supervision and source coverage in the paper optimizer."""

import torch
import torch.nn.functional as F

from emma.algorithms.morphing.objectives.multiview.masks import (
    canonical_mvc_alpha_edge_map as alpha_edge,
    canonical_mvc_lowpass as lowpass,
    canonical_mvc_masked_mean as masked_mean,
    canonical_mvc_mesh_outside_weight as outside_weight,
    canonical_mvc_target_tensor as target_image,
)
from emma.algorithms.morphing.objectives.multiview.mesh import render_precomputed_color_tensor
from emma.algorithms.morphing.objectives.photometric import (
    weighted_image_gradient_loss,
    weighted_l1_loss,
)


def source_coverage_loss(rgb, alpha, mesh, target, args):
    """Preserve reliable source coverage where it lies on the target mesh."""
    source = target_image(target, "source_alpha", rgb)
    if source is None:
        source = target_image(target, "alpha", rgb)
    if source is None:
        return None
    source = source.detach().clamp(0.0, 1.0)
    threshold = args.canonical_mvc_source_alpha_floor_threshold
    softness = max(args.canonical_mvc_source_alpha_floor_softness, 1e-6)
    keep = ((source - threshold) / softness).clamp(0.0, 1.0)
    keep = keep * keep * (3.0 - 2.0 * keep)
    if mesh is not None:
        keep = keep * mesh.detach().clamp(0.0, 1.0)
    preserve = target_image(target, "source_alpha_preserve", rgb)
    if preserve is not None:
        keep = (keep * preserve.detach().clamp(0.0, 1.0)).clamp(0.0, 1.0)
    if keep.sum().item() <= 0.0:
        return None
    gap = (source * args.canonical_mvc_source_alpha_floor - alpha).clamp(0.0, 1.0)
    return args.canonical_mvc_source_alpha_floor_weight * masked_mean(gap, keep)


def side_view_loss(rgb, alpha, target, args):
    """Accumulate the side-view terms in their original floating-point order."""
    if target.get("alpha") is None:
        return None, None
    alpha = alpha.clamp(0.0, 1.0)
    mesh = target_image(target, "mesh_alpha", rgb)
    losses = []
    if args.canonical_mvc_source_alpha_floor_weight > 0.0:
        coverage = source_coverage_loss(rgb, alpha, mesh, target, args)
        if coverage is not None:
            losses.append(coverage)

    if mesh is None:
        return (sum(losses) if losses else None), None

    appearance = None
    texture = target_image(target, "mesh_rgb", rgb)
    trust = target_image(target, "mesh_rgb_mask", rgb)
    if texture is not None:
        w = (mesh.clamp(0.0, 1.0) * alpha.detach()).clamp(0.0, 1.0)
        if trust is not None:
            w = (w * trust.clamp(0.0, 1.0)).clamp(0.0, 1.0)
        kernel = args.canonical_mvc_mesh_rgb_lowpass_kernel
        prediction, reference = lowpass(rgb, kernel), lowpass(texture, kernel)
        color = weighted_l1_loss(prediction, reference, w)
        gradient = weighted_image_gradient_loss(prediction, reference, w)
        appearance = args.canonical_mvc_mesh_rgb_weight * (
            color + args.canonical_mvc_mesh_rgb_gradient_weight * gradient
        )
        losses.append(appearance)

    mesh = mesh.clamp(0.0, 1.0).detach()
    outside, _ = outside_weight(mesh, alpha, args)
    if outside is not None and outside.sum().item() > 0.0:
        excess = (alpha - mesh).clamp(0.0, 1.0)
        losses.append(args.canonical_mvc_mesh_outside_weight *
                      masked_mean(excess, outside.detach().clamp(0.0, 1.0)))

    # The paper supervises the full silhouette, including the background.
    losses.append(args.canonical_mvc_mesh_sil_weight *
                  masked_mean((alpha - mesh).abs(), torch.ones_like(mesh)))
    edge = alpha_edge(mesh)
    if edge.sum().item() > 0.0:
        losses.append(args.canonical_mvc_mesh_edge_weight *
                      masked_mean((alpha_edge(alpha) - edge).abs(), edge))
    return sum(losses), appearance


def multiview_mesh_loss(rgb, cam, gaussians, pipe, target, args):
    alpha = render_gaussian_alpha_map(gaussians, cam, pipe).to(device=rgb.device, dtype=rgb.dtype)
    if alpha.shape[-2:] != rgb.shape[-2:]:
        alpha = F.interpolate(alpha.unsqueeze(0), size=rgb.shape[-2:],
                              mode="bilinear", align_corners=False).squeeze(0)
    return side_view_loss(rgb, alpha, target, args)


def render_gaussian_alpha_map(gaussians, cam, pipe):
    colors = torch.ones((gaussians.get_xyz.shape[0], 3), device=gaussians.get_xyz.device, dtype=gaussians.get_xyz.dtype)
    black = torch.zeros((3,), device=gaussians.get_xyz.device, dtype=gaussians.get_xyz.dtype)
    alpha_rgb = render_precomputed_color_tensor(gaussians, cam, colors, black, pipe).clamp(0.0, 1.0)
    return alpha_rgb.mean(dim=0, keepdim=True).clamp(0.0, 1.0)


def cache_canonical_mvc_targets_on_device(targets, device):
    if targets is None:
        return None
    tensor_count = 0
    byte_count = 0
    for target in targets:
        for key, value in list(target.items()):
            if not torch.is_tensor(value):
                continue
            if value.is_floating_point():
                value = value.to(device=device, dtype=torch.float32)
            else:
                value = value.to(device=device)
            target[key] = value
            tensor_count += 1
            byte_count += value.numel() * value.element_size()
    print(
        f"[INFO] Cached canonical MVC targets on {device}: "
        f"tensors={tensor_count}, memory={byte_count / (1024 ** 2):.1f} MiB"
    )
    return targets
