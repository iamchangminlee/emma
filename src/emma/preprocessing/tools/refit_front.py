"""Fit FLAME geometry against the portrait, then refit the projected texture on fixed geometry."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from emma.preprocessing.tools.texture import (
    erode_mask,
    fitted_views,
    load_gray_tensor_resized,
    load_initial_texture,
    load_texture_update_mask,
    logit_from_rgb,
    masked_mean,
    render_grad,
    save_texture,
    texture_tv,
    write_obj_with_texture,
)
from local_renderer import Renderer as TextureRenderer
from optimization_full_gs_confidence_canonical_mvc import (
    canonical_mvc_load_textured_obj,
    load_rgb_tensor_resized,
)
from PIL import Image
from scene import FlameGaussianModel


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-path", "checkpoint", "texture-obj", "vhap-param", "front-image",
                 "output-dir", "front-camera-json", "motion-npz", "motion-fields"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("ga-timestep", "texture-size", "iters"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--rgb-weight", type=float, required=True)
    parser.add_argument("--optimize-mesh", action="store_true")
    mesh = parser.parse_known_args()[0].optimize_mesh
    if mesh:
        for name in ("depth-map", "depth-mask", "normal-map"):
            parser.add_argument(f"--{name}", required=True)
        weights = ("shape-lr", "static-lr", "shape-reg-weight", "static-reg-weight", "static-smooth-weight",
                   "static-rigid-weight", "max-static-norm", "target-alpha-weight", "target-alpha-thr",
                   "depth-weight", "normal-weight")
    else:
        parser.add_argument("--texture-update-mask", required=True)
        weights = ("lr", "prior-weight", "tv-weight")
    for name in weights:
        parser.add_argument(f"--{name}", type=float, required=True)
    return parser.parse_args()


def foreground_alpha_from_rgb(target: torch.Tensor, white_threshold: float) -> torch.Tensor:
    dist = (1.0 - target).abs().amax(dim=0, keepdim=True)
    softness = max(float(white_threshold), 1e-4)
    return (dist / softness).clamp(0.0, 1.0)


def load_normal_tensor_resized(path: str | Path, width: int, height: int, device: torch.device) -> torch.Tensor:
    arr = np.load(path).astype(np.float32)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Normal map must be HxWx3, got {arr.shape}: {path}")
    # DSINE normals are stored in [-1, 1]; renderer normals are stored as (n + 1) / 2.
    if float(arr.min()) < -0.05:
        arr = arr * 0.5 + 0.5
    arr = np.clip(arr, 0.0, 1.0)
    image = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    if image.size != (int(width), int(height)):
        image = image.resize((int(width), int(height)), Image.Resampling.BILINEAR)
    out = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(out).to(device=device, dtype=torch.float32).permute(2, 0, 1).clamp(0.0, 1.0)


def normalize_depth_in_mask(depth: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = (mask > 0.2).to(depth.dtype)
    denom = m.sum().clamp_min(1.0)
    mean = (depth * m).sum() / denom
    var = ((depth - mean) ** 2 * m).sum() / denom
    return (depth - mean.detach()) / torch.sqrt(var.detach().clamp_min(1e-6))


def relative_depth_loss(
    pred_depth: torch.Tensor, target_depth: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    pred = normalize_depth_in_mask(pred_depth, mask)
    target = normalize_depth_in_mask(target_depth, mask)
    diff = pred - target
    return masked_mean(torch.sqrt(diff * diff + 1e-4), mask)


def normal_cosine_loss(
    pred_normal: torch.Tensor, target_normal: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    pred = F.normalize(pred_normal * 2.0 - 1.0, dim=0, eps=1e-6)
    target = F.normalize(target_normal * 2.0 - 1.0, dim=0, eps=1e-6)
    cos = (pred * target).sum(dim=0, keepdim=True).clamp(-1.0, 1.0)
    return masked_mean(1.0 - cos, mask)


def static_laplacian_loss(gaussians: FlameGaussianModel, delta: torch.Tensor) -> torch.Tensor:
    if delta.ndim == 3:
        delta = delta[0]
    if hasattr(gaussians.flame_model, "laplacian_matrix"):
        lap = gaussians.flame_model.laplacian_matrix.to(device=delta.device, dtype=delta.dtype)
        lap_delta = lap.unsqueeze(0).bmm(delta.unsqueeze(0))
        return lap_delta.pow(2).sum(dim=-1).mean()
    # GA's FlameHead does not always expose VHAP's laplacian matrix.  This
    # uniform edge-Laplacian fallback keeps the same role: discourage local
    # high-frequency static_offset ripples while allowing coherent deformation.
    faces = gaussians.faces.long().to(delta.device)
    edges = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], dim=0)
    return (delta[edges[:, 0]] - delta[edges[:, 1]]).pow(2).sum(dim=-1).mean()


def static_edge_rigid_loss(delta: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    if delta.ndim == 3:
        delta = delta[0]
    faces = faces.long().to(delta.device)
    edges = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], dim=0)
    return (delta[edges[:, 0]] - delta[edges[:, 1]]).var(dim=0).mean()


def current_render_vertices(gaussians: FlameGaussianModel, timestep: int) -> torch.Tensor:
    gaussians.select_mesh_by_timestep(int(timestep))
    render_v = gaussians.verts
    if render_v.ndim == 3:
        render_v = render_v[0]
    return render_v


def fit_geometry(args, gaussians, renderer, mesh, cam, target, texture):
    """Optimize shape and per-vertex offsets while keeping the VHAP texture fixed."""
    device = texture.device
    depth = load_gray_tensor_resized(args.depth_map, cam.image_width, cam.image_height, device)
    depth_mask = load_gray_tensor_resized(args.depth_mask, cam.image_width, cam.image_height, device)
    normal = load_normal_tensor_resized(args.normal_map, cam.image_width, cam.image_height, device)
    alpha = foreground_alpha_from_rgb(target, args.target_alpha_thr)

    flame = gaussians.flame_param
    base_shape = flame["shape"].detach().clone()
    flame["static_offset"] = flame["static_offset"].detach().clone()
    delta_shape = torch.nn.Parameter(torch.zeros_like(base_shape))
    delta_static = torch.nn.Parameter(torch.zeros_like(flame["static_offset"]))
    flame["delta_static_offset"] = delta_static
    optimizer = torch.optim.Adam([
        {"params": [delta_shape], "lr": args.shape_lr},
        {"params": [delta_static], "lr": args.static_lr},
    ])
    for _ in range(args.iters):
        optimizer.zero_grad(set_to_none=True)
        flame["shape"] = base_shape + delta_shape
        vertices = current_render_vertices(gaussians, args.ga_timestep)
        image = render_grad(renderer, mesh, vertices, texture, cam)
        valid = erode_mask(image["alpha"], 3)
        surface = depth_mask * valid.detach().clamp(0, 1)
        excess = torch.relu(delta_static.norm(dim=-1) - args.max_static_norm)
        loss = (
            args.rgb_weight * masked_mean((image["rgb"] - target).abs(), valid)
            + args.depth_weight * relative_depth_loss(image["depth"], depth, surface)
            + args.normal_weight * normal_cosine_loss(image["normal"], normal, surface)
            + args.target_alpha_weight * (image["alpha"] - alpha).abs().mean()
            + args.shape_reg_weight * delta_shape.square().mean()
            + args.static_reg_weight * delta_static.abs().mean()
            + args.static_smooth_weight * static_laplacian_loss(gaussians, delta_static)
            + args.static_rigid_weight * static_edge_rigid_loss(delta_static, gaussians.faces)
            + args.static_reg_weight * 10.0 * excess.square().mean()
        )
        loss.backward()
        optimizer.step()
    flame["shape"] = base_shape + delta_shape.detach()
    flame["delta_static_offset"] = delta_static.detach()


def fit_texture(args, gaussians, renderer, mesh, cam, target, original):
    """Update only the UV texels covered by the dense front projection."""
    vertices = current_render_vertices(gaussians, args.ga_timestep).detach()
    mask = load_texture_update_mask(args.texture_update_mask, original.device, original.shape[:2])
    logits = torch.nn.Parameter(logit_from_rgb(original))
    optimizer = torch.optim.Adam([logits], lr=args.lr)
    for _ in range(args.iters):
        optimizer.zero_grad(set_to_none=True)
        texture = original * (1.0 - mask) + logits.sigmoid() * mask
        image = render_grad(renderer, mesh, vertices, texture, cam)
        valid = erode_mask(image["alpha"], 3)
        loss = (
            args.rgb_weight * masked_mean((image["rgb"] - target).abs(), valid)
            + args.prior_weight * (texture - original).abs().mean()
            + args.tv_weight * texture_tv(texture)
        )
        loss.backward()
        optimizer.step()
    return original * (1.0 - mask) + logits.detach().sigmoid() * mask


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gaussians, (cam,) = fitted_views(args)
    device = gaussians._xyz.device
    textured_mesh = canonical_mvc_load_textured_obj(args.texture_obj, device=device)
    if textured_mesh.vt is None or textured_mesh.ft is None:
        raise ValueError("Texture OBJ must contain UV coordinates and UV faces")
    textured_mesh.auto_normal()

    target = load_rgb_tensor_resized(args.front_image, cam.image_width, cam.image_height).to(device=device)
    renderer = TextureRenderer()
    texture = load_initial_texture(args.texture_obj, device, args.texture_size)
    if args.optimize_mesh:
        fit_geometry(args, gaussians, renderer, textured_mesh, cam, target, texture)
    else:
        texture = fit_texture(args, gaussians, renderer, textured_mesh, cam, target, texture)

    refined_texture = out_dir / "ga_front_refit_texture.png"
    refined_obj = out_dir / "ga_front_refit_mesh.obj"
    refined_mtl = out_dir / "ga_front_refit_mesh.mtl"
    refined_param = out_dir / "ga_front_refit_shape_static.npz"
    save_texture(texture, refined_texture)
    write_obj_with_texture(Path(args.texture_obj), refined_obj, refined_mtl, refined_texture.name)
    np.savez(
        refined_param,
        shape=gaussians.flame_param["shape"].detach().cpu().numpy(),
        static_offset=gaussians.get_total_static_offset().detach().cpu().numpy(),
    )


if __name__ == "__main__":
    main()
