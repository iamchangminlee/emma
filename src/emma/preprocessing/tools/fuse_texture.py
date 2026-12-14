"""Project the portrait into UV space and fuse completed views on the neutral mesh."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from emma.preprocessing.tools.texture import (
    fitted_views,
    load_atlas,
    load_texture_update_mask,
    save_texture,
)
import nvdiffrast.torch as dr
from emma.rendering.mesh import MeshProjection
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
        "front-image",
        "initial-texture",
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
    parser.add_argument("--target-dir", type=Path)
    parser.add_argument("--texture-update-mask")
    parser.add_argument("--texture-protect-mask")
    parser.add_argument("--target-blur", type=float, default=0.0)
    parser.add_argument("--robust-scale", type=float, default=0.08)
    parser.add_argument("--robust-weight-floor", type=float, default=0.05)
    parser.add_argument("--variance-scale", type=float, default=0.04)
    parser.add_argument("--blend-power", type=float, default=1.0)
    args = parser.parse_args()
    if args.camera_ids and not (args.target_dir and args.texture_update_mask and args.texture_protect_mask):
        parser.error("side-view fusion requires completed views, update mask and protection mask")
    return args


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
    from scipy import ndimage

    src = observed_update.detach().cpu().numpy()[..., 0] > 0.5
    dst = no_vote_update.detach().cpu().numpy()[..., 0] > 0.5
    if not src.any() or not dst.any():
        return consensus
    inds = ndimage.distance_transform_edt(~src, return_distances=False, return_indices=True)
    cons_np = consensus.detach().cpu().numpy()
    filled = cons_np.copy()
    filled[dst] = cons_np[inds[0][dst], inds[1][dst]]
    return torch.from_numpy(filled).to(device=consensus.device, dtype=consensus.dtype)


def rasterize_uv(renderer, mesh: CanonicalMVCTexturedMesh, render_v: torch.Tensor, cam, min_alpha: float):
    h, w = int(cam.image_height), int(cam.image_width)
    view = MeshProjection(renderer, mesh, render_v, cam)
    texc, _ = view.uv
    valid = view.visible[0, :h, :w, 0].float() > min_alpha
    return texc[0, :h, :w].clamp(0, 1), valid


def project_samples(renderer, mesh, vertices, cameras, args):
    """Both voting passes use the same calibrated texel indices and sampled colors."""
    htex = wtex = args.texture_size
    device = vertices.device
    samples = []
    for idx, cam in enumerate(cameras):
        uv, valid = rasterize_uv(renderer, mesh, vertices, cam, min_alpha=args.min_alpha)
        blur = 0.0 if idx == args.front_id else args.target_blur
        rgb = load_rgb(
            args.front_image if idx == args.front_id else args.target_dir / f"00000_{idx:02d}.png",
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
        # The atlas is already flipped, so its row coordinate is v.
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
        samples.append((lin, rgbv))
    return samples


def scatter_pass(samples, args, device, mean_ref=None):
    """Average the first pass. Downweight outliers in the second pass and retain ties for the best side votes."""
    htex = wtex = args.texture_size
    sum_rgb = torch.zeros((htex * wtex, 3), device=device)
    sum_sq = torch.zeros_like(sum_rgb) if mean_ref is not None and args.camera_ids else None
    count = torch.zeros((htex * wtex, 1), device=device)
    candidates = []
    for lin, rgbv in samples:
        if mean_ref is None:
            weight = torch.ones_like(rgbv[:, :1])
        else:
            ref = mean_ref.view(-1, 3)[lin]
            distance = torch.linalg.vector_norm(rgbv - ref, dim=1, keepdim=True)
            weight = torch.exp(-((distance / max(args.robust_scale, 1e-6)) ** 2)).clamp(
                args.robust_weight_floor, 1.0
            )
            if sum_sq is not None:
                sum_sq.index_add_(0, lin, (rgbv * rgbv) * weight)
                candidates.append((lin, rgbv, weight.squeeze(-1)))
        sum_rgb.index_add_(0, lin, rgbv * weight)
        count.index_add_(0, lin, weight)

    mean = (sum_rgb / count.clamp_min(1e-6)).view(htex, wtex, 3).clamp(0, 1)
    if sum_sq is None:
        return mean, None, count.view(htex, wtex, 1)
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
    mesh = canonical_mvc_load_textured_obj(args.aligned_obj, device=device)
    renderer = dr.RasterizeCudaContext()
    original = load_atlas(args.initial_texture, device, args.texture_size)

    samples = project_samples(renderer, mesh, vertices, cameras, args)
    mean, _, _ = scatter_pass(samples, args, device)
    consensus, variance, count = scatter_pass(samples, args, device, mean)
    del samples
    observed = (count >= 1.0).float()
    if args.camera_ids:
        update_mask = load_texture_update_mask(args.texture_update_mask, device, original.shape[:2])
        protected = load_texture_update_mask(args.texture_protect_mask, device, original.shape[:2])
        update_mask = update_mask * (protected <= 0.5)
        observed_update = observed * update_mask
        no_vote_update = update_mask * (1.0 - observed)
        consensus = nearest_fill_unobserved_update(consensus, observed_update, no_vote_update)
        confidence = observed * torch.exp(-variance / max(args.variance_scale, 1e-6)) * (count / (count + 1.0))
        blend = (update_mask * confidence).clamp(0, 1) ** max(args.blend_power, 1e-6)
        blend = torch.maximum(torch.maximum(blend, observed_update), no_vote_update)
    else:
        # The front projection replaces every observed texel before feathering.
        blend = observed
    texture = (original * (1.0 - blend) + consensus * blend).clamp(0, 1)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    atlas = out / "consensus_blended_texture.png"
    save_texture(texture, atlas)
    if args.camera_ids:
        # Only the final atlas needs an OBJ and material. Geometry stays in the fitted FLAME file.
        obj = out / "consensus_texture_mesh.obj"
        material = obj.with_suffix(".mtl")
        lines = Path(args.aligned_obj).read_text(encoding="utf-8", errors="ignore").splitlines()
        index = next((i for i, line in enumerate(lines) if line.startswith("mtllib ")), 0)
        geometry = [line for line in lines if not line.startswith("mtllib ")]
        geometry.insert(index, f"mtllib {material.name}")
        obj.write_text("\n".join(geometry) + "\n", encoding="utf-8")
        material.write_text(f"newmtl Material\nmap_Kd {atlas.name}\n", encoding="utf-8")
    else:
        save_gray(observed, out / "side_observed_vote_mask.png")


if __name__ == "__main__":
    fuse_texture(parse_args())
