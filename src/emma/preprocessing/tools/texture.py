"""Texture sampling, mesh deformation and differentiable rendering for the frontal fit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scene import FlameGaussianModel


def fitted_views(args, camera_ids=""):
    """A fitted neutral mesh, a saved front camera and optionally the ordered scene cameras."""
    from emma.algorithms.morphing.optimizer.views.cameras import (
        build_minicam_from_saved_json,
        pick_reference_scene_camera,
    )
    from emma.rendering.multiview import scene_cameras
    from emma.rendering.flame import load_fitted_identity
    from emma.rendering.model import load_gaussian_model

    gaussians, scene = load_gaussian_model(
        checkpoint=args.checkpoint, source_path=args.source_path, separate_splits=True,
    )
    load_fitted_identity(gaussians.flame_param, args.vhap_param)
    apply_single_motion_npz(gaussians, args.motion_npz, args.motion_fields)
    gaussians.select_mesh_by_timestep(args.ga_timestep)
    reference = pick_reference_scene_camera(scene, args.ga_timestep)
    front, _, _ = build_minicam_from_saved_json(args.front_camera_json, reference)
    cameras = [front]
    if camera_ids:
        cameras.extend(camera for _, _, camera in scene_cameras(scene, args.source_path, args.ga_timestep, camera_ids))
    return gaussians, cameras


def logit_from_rgb(rgb: torch.Tensor) -> torch.Tensor:
    rgb = rgb.clamp(1e-4, 1.0 - 1e-4)
    return torch.log(rgb / (1.0 - rgb))


def load_texture_update_mask(
    path: str, device: torch.device, texture_hw: tuple[int, int], blur: float = 0.0
) -> torch.Tensor:
    from PIL import ImageFilter

    h, w = texture_hw
    image = Image.open(path).convert("L")
    if image.size != (w, h):
        image = image.resize((w, h), Image.Resampling.BILINEAR)
    if float(blur) > 0:
        image = image.filter(ImageFilter.GaussianBlur(float(blur)))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    # Internal texture tensors are vertically flipped to match nvdiffrast/VHAP UV convention.
    arr = arr[::-1].copy()
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32).unsqueeze(-1).clamp(0.0, 1.0)


def load_atlas(path, device, texture_size):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    if rgb.shape[:2] != (texture_size, texture_size):
        raise ValueError(f"Unexpected atlas size {rgb.shape} in {path}")
    return torch.as_tensor(rgb[::-1].copy(), device=device)


def load_initial_texture(albedo: torch.Tensor, texture_size: int) -> torch.Tensor:
    if albedo is None:
        raise ValueError("The tracked mesh must have a diffuse texture")
    tex = albedo.permute(2, 0, 1).unsqueeze(0)
    if texture_size > 0 and (tex.shape[-1] != texture_size or tex.shape[-2] != texture_size):
        tex = F.interpolate(tex, size=(texture_size, texture_size), mode="bilinear", align_corners=False)
    return tex.squeeze(0).permute(1, 2, 0).contiguous().clamp(0.0, 1.0)


def load_gray_tensor_resized(path: str | Path, width: int, height: int, device: torch.device) -> torch.Tensor:
    image = Image.open(path).convert("L")
    if image.size != (int(width), int(height)):
        image = image.resize((int(width), int(height)), Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32).unsqueeze(0).clamp(0.0, 1.0)


@torch.no_grad()
def apply_single_motion_npz(
    gaussians: FlameGaussianModel,
    npz_path: str,
    fields: str = "translation,rotation,neck_pose,jaw_pose,eyes_pose,expr",
) -> None:
    if not npz_path:
        return
    data = np.load(npz_path)
    valid = {"translation", "rotation", "neck_pose", "jaw_pose", "eyes_pose", "expr"}
    selected = [field.strip() for field in str(fields).split(",") if field.strip()]
    unknown = sorted(set(selected) - valid)
    if unknown:
        raise ValueError(f"Unknown motion fields: {unknown}; valid={sorted(valid)}")
    for key in selected:
        if key not in data or key not in gaussians.flame_param:
            continue
        target = gaussians.flame_param[key]
        value = torch.from_numpy(data[key]).to(device=target.device, dtype=target.dtype)
        if value.dim() == target.dim() and value.shape[0] == 1:
            value = value[0]
        if value.shape != target.shape[1:]:
            raise RuntimeError(
                f"{key} shape mismatch: npz {tuple(value.shape)} vs target timestep {tuple(target.shape[1:])}"
            )
        gaussians.flame_param[key] = value.unsqueeze(0).expand(target.shape[0], *value.shape).clone()
    if "dynamic_offset" in gaussians.flame_param:
        gaussians.flame_param["dynamic_offset"] = torch.zeros_like(gaussians.flame_param["dynamic_offset"])


def masked_mean(value: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mask = mask.to(device=value.device, dtype=value.dtype)
    return (value * mask).sum() / mask.sum().clamp_min(eps)


def texture_tv(texture: torch.Tensor) -> torch.Tensor:
    dx = torch.abs(texture[:, 1:] - texture[:, :-1]).mean()
    dy = torch.abs(texture[1:, :] - texture[:-1, :]).mean()
    return 0.5 * (dx + dy)


def erode_mask(mask: torch.Tensor, kernel: int) -> torch.Tensor:
    kernel = int(kernel)
    if kernel <= 1:
        return mask
    if kernel % 2 == 0:
        kernel += 1
    inv = -F.max_pool2d(-mask.unsqueeze(0), kernel_size=kernel, stride=1, padding=kernel // 2).squeeze(0)
    return inv.clamp(0.0, 1.0)


def save_texture(texture_flipped: torch.Tensor, out_path: Path) -> None:
    tex = texture_flipped.detach().float().cpu().clamp(0, 1).numpy()
    tex = tex[::-1].copy()
    image = Image.fromarray((tex * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    image.save(out_path)
