"""Project the portrait into UV space and fuse completed views on the neutral mesh."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F
from emma.preprocessing.tools.texture import (
    fitted_views,
    load_initial_texture,
    load_texture_update_mask,
    save_texture,
    write_obj_with_texture,
)
from local_renderer import Renderer
from optimization_full_gs_confidence_canonical_mvc import (
    CanonicalMVCTexturedMesh,
    canonical_mvc_load_textured_obj,
)
from PIL import Image, ImageFilter


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source-path",
        "checkpoint",
        "aligned-obj",
        "vhap-param",
        "target-dir",
        "output-dir",
        "camera-ids",
        "motion-npz",
        "motion-fields",
        "front-camera-json",
    ):
        parser.add_argument(f"--{name}", required=True)
    for name in ("texture-size", "ga-timestep", "front-id", "uv-splat-radius"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--min-alpha", type=float, required=True)
    parser.add_argument("--texture-update-mask")
    parser.add_argument("--texture-protect-mask")
    parser.add_argument("--target-blur", type=float, default=0.0)
    parser.add_argument("--robust-scale", type=float, default=0.08)
    parser.add_argument("--robust-weight-floor", type=float, default=0.05)
    parser.add_argument("--variance-scale", type=float, default=0.04)
    parser.add_argument("--blend-power", type=float, default=1.0)
    return parser.parse_args()


def load_rgb(path: Path, width: int, height: int, device: torch.device, blur: float = 0.0) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    if image.size != (int(width), int(height)):
        image = image.resize((int(width), int(height)), Image.Resampling.BILINEAR)
    if blur > 0:
        image = image.filter(ImageFilter.GaussianBlur(float(blur)))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32)


def save_gray(gray_flipped: torch.Tensor, path: Path) -> None:
    arr = gray_flipped.detach().cpu().float().clamp(0, 1).numpy()
    if arr.ndim == 3:
        arr = arr[..., 0]
    arr = arr[::-1].copy()
    Image.fromarray((arr * 255 + 0.5).astype(np.uint8), "L").save(path)


def nearest_fill_unobserved_update(
    consensus: torch.Tensor,
    observed_update: torch.Tensor,
    no_vote_update: torch.Tensor,
) -> torch.Tensor:
    """Copy consensus colors from the nearest observed update texel."""
    if float(no_vote_update.max().detach().cpu()) <= 0:
        return consensus
    if float(observed_update.max().detach().cpu()) <= 0:
        return consensus
    from scipy import ndimage

    src = observed_update.detach().cpu().numpy()[..., 0] > 0.5
    dst = no_vote_update.detach().cpu().numpy()[..., 0] > 0.5
    if not src.any() or not dst.any():
        return consensus
    _dist, inds = ndimage.distance_transform_edt(~src, return_indices=True)
    cons_np = consensus.detach().cpu().numpy()
    filled = cons_np.copy()
    filled[dst] = cons_np[inds[0][dst], inds[1][dst]]
    return torch.from_numpy(filled).to(device=consensus.device, dtype=consensus.dtype)


def rasterize_uv(renderer, mesh: CanonicalMVCTexturedMesh, render_v: torch.Tensor, cam, min_alpha: float):
    h, w = int(cam.image_height), int(cam.image_width)
    render_h = ((h + 7) // 8) * 8
    render_w = ((w + 7) // 8) * 8
    v_homo = F.pad(render_v, pad=(0, 1), mode="constant", value=1.0).unsqueeze(0)
    mvp = cam.full_proj_transform.T[None, ...].to(device=render_v.device, dtype=torch.float32)
    v_clip = torch.bmm(v_homo, mvp.transpose(1, 2)).float()
    rast, rast_db = dr.rasterize(renderer.glctx, v_clip, mesh.f, (render_h, render_w))
    alpha = (rast[..., 3:] > 0).float()
    texc, _ = dr.interpolate(mesh.vt[None, ...].float(), rast, mesh.ft, rast_db=rast_db, diff_attrs="all")
    valid = alpha[0, :h, :w, 0] > float(min_alpha)
    return texc[0, :h, :w].clamp(0, 1), valid


def scatter_pass(renderer, mesh, vertices, cameras, args, mean_ref=None):
    """Average the first pass. Downweight outliers in the second pass and retain ties for the best side votes."""
    htex = wtex = args.texture_size
    device = vertices.device
    sum_rgb = torch.zeros((htex * wtex, 3), device=device)
    sum_sq = torch.zeros_like(sum_rgb)
    count = torch.zeros((htex * wtex, 1), device=device)
    candidates = []
    for idx, cam in enumerate(cameras):
        uv, valid = rasterize_uv(renderer, mesh, vertices, cam, min_alpha=args.min_alpha)
        blur = 0.0 if idx == args.front_id else args.target_blur
        rgb = load_rgb(
            Path(args.target_dir) / f"00000_{idx:02d}.png",
            int(cam.image_width),
            int(cam.image_height),
            device,
            blur=blur,
        )
        uvv = uv[valid]
        rgbv = rgb[valid]
        if uvv.numel() == 0:
            continue
        x = torch.clamp((uvv[:, 0] * (wtex - 1)).round().long(), 0, wtex - 1)
        # Texture tensors are stored in the same flipped convention used by
        # canonical_mvc_load_textured_obj/load_initial_texture.  Because save_tex()
        # flips tensors back only for image inspection, the internal atlas row for
        # a UV sample is v, not (1-v).  Using (1-v) here double-flipped consensus
        # visualizations and wrote samples to the opposite side of the atlas.
        y = torch.clamp((uvv[:, 1] * (htex - 1)).round().long(), 0, htex - 1)
        radius = max(0, args.uv_splat_radius)
        if radius > 0:
            offsets = torch.arange(-radius, radius + 1, device=device, dtype=torch.long)
            oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
            ox = ox.reshape(1, -1)
            oy = oy.reshape(1, -1)
            x = (x[:, None] + ox).clamp(0, wtex - 1).reshape(-1)
            y = (y[:, None] + oy).clamp(0, htex - 1).reshape(-1)
            repeat = int((2 * radius + 1) ** 2)
            rgbv = rgbv[:, None, :].expand(-1, repeat, -1).reshape(-1, 3)
        lin = y * wtex + x
        if mean_ref is None:
            weight = torch.ones_like(rgbv[:, :1])
        else:
            ref = mean_ref.view(-1, 3)[lin]
            distance = torch.linalg.vector_norm(rgbv - ref, dim=1, keepdim=True)
            weight = torch.exp(-((distance / max(args.robust_scale, 1e-6)) ** 2)).clamp(
                args.robust_weight_floor, 1.0
            )
            sum_sq.index_add_(0, lin, (rgbv * rgbv) * weight)
            if args.camera_ids:
                candidates.append((lin, rgbv, weight.squeeze(-1)))
        sum_rgb.index_add_(0, lin, rgbv * weight)
        count.index_add_(0, lin, weight)

    mean = (sum_rgb / count.clamp_min(1e-6)).view(htex, wtex, 3).clamp(0, 1)
    if mean_ref is None:
        return mean, None, None
    squared = (sum_sq / count.clamp_min(1e-6)).view(htex, wtex, 3).clamp(0, 1)
    variance = (squared - mean * mean).clamp_min(0).mean(dim=-1, keepdim=True)
    if candidates:
        all_lin, all_rgb, all_score = (torch.cat(chunks) for chunks in zip(*candidates))
        best_score = torch.full((htex * wtex,), -1.0, device=device)
        best_score.scatter_reduce_(0, all_lin, all_score, reduce="amax", include_self=True)
        keep = all_score >= (best_score[all_lin] - 1e-7)
        best_sum = torch.zeros((htex * wtex, 3), device=device, dtype=torch.float32)
        best_count = torch.zeros((htex * wtex, 1), device=device, dtype=torch.float32)
        best_sum.index_add_(0, all_lin[keep], all_rgb[keep])
        best_count.index_add_(
            0, all_lin[keep], torch.ones((int(keep.sum().item()), 1), device=device, dtype=torch.float32)
        )
        best_mean = (best_sum / best_count.clamp_min(1e-6)).view(htex, wtex, 3).clamp(0, 1)
        best_obs = (best_count.view(htex, wtex, 1) > 0).float()
        mean = best_mean * best_obs + mean * (1.0 - best_obs)
    return mean, variance, count.view(htex, wtex, 1)


@torch.no_grad()
def fuse_texture(args):
    """The side renders use the capture pose. UV voting uses one neutral mesh for every camera."""
    gaussians, cameras = fitted_views(args, args.camera_ids)
    vertices = gaussians.verts.reshape(-1, 3).detach()
    device = vertices.device
    mesh = canonical_mvc_load_textured_obj(args.aligned_obj, device=device).auto_normal()
    renderer = Renderer()
    original = load_initial_texture(args.aligned_obj, device, args.texture_size)
    update_mask = torch.ones_like(original[..., :1])
    if args.camera_ids:
        update_mask = load_texture_update_mask(args.texture_update_mask, device, original.shape[:2])
        protected = load_texture_update_mask(args.texture_protect_mask, device, original.shape[:2])
        update_mask = update_mask * (protected <= 0.5)

    mean, _, _ = scatter_pass(renderer, mesh, vertices, cameras, args)
    consensus, variance, count = scatter_pass(renderer, mesh, vertices, cameras, args, mean)
    observed = (count >= 1.0).float()
    observed_update = observed * update_mask
    no_vote_update = update_mask * (1.0 - observed)
    if args.camera_ids:
        consensus = nearest_fill_unobserved_update(consensus, observed_update, no_vote_update)

    confidence = observed * torch.exp(-variance / max(args.variance_scale, 1e-6)) * (count / (count + 1.0))
    blend = (update_mask * confidence).clamp(0, 1) ** max(args.blend_power, 1e-6)
    blend = torch.maximum(blend, observed_update)
    if args.camera_ids:
        blend = torch.maximum(blend, no_vote_update)
    texture = (original * (1.0 - blend) + consensus * blend).clamp(0, 1)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_texture(original, out / "base_texture.png")
    save_texture(texture, out / "consensus_blended_texture.png")
    save_gray(observed, out / "side_observed_vote_mask.png")
    obj = out / "consensus_texture_mesh.obj"
    write_obj_with_texture(Path(args.aligned_obj), obj, obj.with_suffix(".mtl"), "consensus_blended_texture.png")


if __name__ == "__main__":
    fuse_texture(parse_args())
