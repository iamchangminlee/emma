"""Texture sampling, mesh deformation and differentiable rendering for the frontal fit."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from local_renderer import Renderer as CanonicalMVCTextureRenderer
from optimization_full_gs_confidence_canonical_mvc import (
    CanonicalMVCTexturedMesh,
    canonical_mvc_load_mtl_texture,
)
from PIL import Image
from scene import FlameGaussianModel


def load_source_scene(args, output_dir):
    """Use the editor's FLAME binding and camera splits for all preprocessing renders."""
    from arguments import ModelParams, OptimizationParams
    from optimization_full_gs_confidence_canonical_mvc import load_checkpoint
    from scene import Scene

    parser = argparse.ArgumentParser(add_help=False)
    model, optimizer = ModelParams(parser), OptimizationParams(parser)
    model_dir = output_dir / "_tmp_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    options = parser.parse_args(
        [
            "--source_path",
            str(args.source_path),
            "--model_path",
            str(model_dir),
            "--white_background",
            "--eval",
            "--bind_to_mesh",
        ]
    )
    dataset, opt = model.extract(options), optimizer.extract(options)
    gaussians = FlameGaussianModel(
        dataset.sh_degree, dataset.disable_flame_static_offset, dataset.not_finetune_flame_params
    )
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    load_checkpoint(gaussians, opt, args.checkpoint, different_data=True)
    return gaussians, scene


def fitted_views(args, camera_ids=""):
    """A fitted neutral mesh, a saved front camera and optionally the ordered scene cameras."""
    from emma.algorithms.morphing.optimizer.views.cameras import (
        build_minicam_from_saved_json,
        pick_reference_scene_camera,
    )
    from emma.rendering.multiview import scene_cameras

    gaussians, scene = load_source_scene(args, Path(args.output_dir))
    copy_shape_static_from_vhap(gaussians, args.vhap_param)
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


def load_initial_texture(obj_path: str, device: torch.device, texture_size: int) -> torch.Tensor:
    tex_path = canonical_mvc_load_mtl_texture(obj_path)
    if tex_path is None:
        raise FileNotFoundError(f"OBJ has no MTL map_Kd texture: {obj_path}")
    image = Image.open(tex_path).convert("RGB")
    image_np = np.asarray(image, dtype=np.float32) / 255.0
    image_np = image_np[::-1].copy()
    tex = torch.tensor(image_np, device=device).permute(2, 0, 1).unsqueeze(0)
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
def copy_shape_static_from_vhap(gaussians: FlameGaussianModel, npz_path: str) -> None:
    data = np.load(npz_path)
    for key in ("shape", "static_offset"):
        if key not in data or key not in gaussians.flame_param:
            continue
        target = gaussians.flame_param[key]
        value = torch.from_numpy(data[key]).to(device=target.device, dtype=target.dtype)
        if value.dim() == target.dim() and value.shape[0] == 1:
            value = value[0]
        if value.dim() == target.dim() - 1:
            if tuple(value.shape) != tuple(target.shape[1:]):
                raise RuntimeError(
                    f"{key} shape mismatch: npz {tuple(value.shape)} vs target {tuple(target.shape[1:])}"
                )
            gaussians.flame_param[key] = value.unsqueeze(0).expand(target.shape[0], *value.shape).clone()
        elif value.shape == target.shape:
            gaussians.flame_param[key] = value.clone()
        else:
            raise RuntimeError(f"{key} shape mismatch: npz {tuple(value.shape)} vs target {tuple(target.shape)}")
    if gaussians.flame_param_orig is not None:
        gaussians.flame_param_orig = {k: v.detach().clone() for k, v in gaussians.flame_param.items()}
    gaussians.select_mesh_by_timestep(0)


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
    if gaussians.flame_param_orig is not None:
        gaussians.flame_param_orig = {k: v.detach().clone() for k, v in gaussians.flame_param.items()}
    gaussians.select_mesh_by_timestep(0)


def render_grad(
    renderer: CanonicalMVCTextureRenderer,
    textured_mesh: CanonicalMVCTexturedMesh,
    render_v: torch.Tensor,
    texture: torch.Tensor,
    cam,
    spp: int = 1,
) -> dict[str, torch.Tensor]:
    render_mesh = CanonicalMVCTexturedMesh(
        v=render_v,
        f=textured_mesh.f,
        vt=textured_mesh.vt,
        ft=textured_mesh.ft,
        albedo=texture,
    ).auto_normal()
    h, w = int(cam.image_height), int(cam.image_width)
    render_h = ((h + 7) // 8) * 8
    render_w = ((w + 7) // 8) * 8
    mvp = cam.full_proj_transform.T[None, ...].to(device=render_v.device, dtype=torch.float32)
    bg = torch.tensor([1.0, 1.0, 1.0], device=render_v.device, dtype=torch.float32)
    pkg = renderer(
        render_mesh,
        mvp,
        h=render_h,
        w=render_w,
        spp=max(1, int(spp)),
        bg_color=bg,
        shading_mode="albedo",
    )
    rgb = pkg["image"][:, :h, :w].permute(0, 3, 1, 2).clamp(0.0, 1.0)
    alpha = pkg["alpha"][:, :h, :w].permute(0, 3, 1, 2).clamp(0.0, 1.0)
    out = {"rgb": rgb[0], "alpha": alpha[0]}
    if "normal" in pkg and pkg["normal"] is not None:
        normal = pkg["normal"][:, :h, :w].permute(0, 3, 1, 2).clamp(0.0, 1.0)
        out["normal"] = normal[0]
    if "depth" in pkg and pkg["depth"] is not None:
        depth = pkg["depth"][:, :h, :w].permute(0, 3, 1, 2)
        out["depth"] = depth[0]
    return out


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


def write_obj_with_texture(source_obj: Path, out_obj: Path, out_mtl: Path, texture_name: str) -> None:
    lines = source_obj.read_text(encoding="utf-8", errors="ignore").splitlines()
    new_lines = []
    wrote_mtl = False
    for line in lines:
        if line.startswith("mtllib "):
            if not wrote_mtl:
                new_lines.append(f"mtllib {out_mtl.name}")
                wrote_mtl = True
            continue
        new_lines.append(line)
    if not wrote_mtl:
        new_lines.insert(0, f"mtllib {out_mtl.name}")
    out_obj.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    out_mtl.write_text(f"newmtl Material\nmap_Kd {texture_name}\n", encoding="utf-8")
