#!/usr/bin/env python3
"""Fit target FLAME geometry and UV texture in an authenticated GA frame.

This is the production target-fitting entrypoint used by the native EMMS
preprocessing graph. It reuses the pinned GA renderer/loaders and exposes the
submitted shape, static-offset, and UV-protection controls explicitly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ems4d.tools import ga_front_texture_refit as base
from optimization_full_gs_confidence_canonical_mvc import CanonicalMVCTexturedMesh


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-path", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--texture-obj", required=True)
    p.add_argument("--vhap-param", required=True)
    p.add_argument("--front-image", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--front-id", type=int, default=0)
    p.add_argument("--front-camera-json", default="")
    p.add_argument("--ga-timestep", type=int, default=0)
    p.add_argument("--motion-npz", default="")
    p.add_argument("--motion-fields", default="translation,rotation,neck_pose,jaw_pose,eyes_pose,expr")
    p.add_argument("--texture-size", type=int, default=2048)
    p.add_argument("--texture-update-mask", default="")
    p.add_argument("--texture-update-mask-blur", type=float, default=0.0)
    p.add_argument(
        "--texture-protect-mask",
        default="",
        help="UV mask whose white texels remain exactly equal to the input texture.",
    )
    p.add_argument("--texture-protect-mask-blur", type=float, default=0.0)
    p.add_argument("--iters", type=int, default=150)
    p.add_argument("--lr", type=float, default=0.008)
    p.add_argument("--freeze-texture", action="store_true")
    p.add_argument("--rgb-weight", type=float, default=5.0)
    p.add_argument(
        "--rgb-face-regions",
        default="",
        help="If set, compute RGB loss only on frontmost pixels whose FLAME faces belong to these regions.",
    )
    p.add_argument("--rgb-face-region-dilate", type=int, default=2)
    p.add_argument("--prior-weight", type=float, default=0.15)
    p.add_argument("--tv-weight", type=float, default=0.001)
    p.add_argument("--target-alpha-erode", type=int, default=3)
    p.add_argument("--target-alpha-weight", type=float, default=0.0)
    p.add_argument("--target-alpha-thr", type=float, default=0.04)
    p.add_argument("--depth-map", default="")
    p.add_argument("--depth-mask", default="")
    p.add_argument("--normal-map", default="")
    p.add_argument("--depth-weight", type=float, default=0.0)
    p.add_argument("--normal-weight", type=float, default=0.0)
    p.add_argument("--depth-invert", action="store_true")
    p.add_argument("--depth-loss-mode", choices=("l1", "one_sided"), default="l1")
    p.add_argument("--spp", type=int, default=1)
    p.add_argument("--save-every", type=int, default=50)

    p.add_argument("--optimize-mesh", action="store_true")
    p.add_argument("--freeze-shape", action="store_true")
    p.add_argument("--freeze-static", action="store_true")
    p.add_argument("--shape-lr", type=float, default=5.0e-4)
    p.add_argument("--static-lr", type=float, default=5.0e-4)
    p.add_argument("--shape-reg-weight", type=float, default=3.0)
    p.add_argument("--static-reg-weight", type=float, default=300.0)
    p.add_argument("--static-smooth-weight", type=float, default=1.0e6)
    p.add_argument("--static-rigid-weight", type=float, default=300.0)
    p.add_argument("--max-static-norm", type=float, default=0.015)
    p.add_argument("--hard-clamp-static", action="store_true")
    p.add_argument(
        "--max-shape-delta-norm",
        type=float,
        default=2.0,
        help="Hard global L2 cap on the added FLAME shape coefficients; <=0 disables.",
    )
    p.add_argument(
        "--mesh-anchor-regions",
        default="left_eye_region,right_eye_region,eyelids,eyeballs",
        help="Comma-separated FLAME vertex regions anchored to their pre-refit 3D positions.",
    )
    p.add_argument("--mesh-anchor-weight", type=float, default=2000.0)
    p.add_argument(
        "--eye-rigid-translation",
        action="store_true",
        help="Optimize one bounded XYZ translation per eyeball instead of deforming its vertices independently.",
    )
    p.add_argument("--eye-translation-lr", type=float, default=1.0e-4)
    p.add_argument("--max-eye-translation", type=float, default=0.004)
    return p.parse_args()


def build_anchor_ids(gaussians, regions: str, vertex_count: int, device: torch.device) -> tuple[torch.Tensor, list[str]]:
    requested = [item.strip() for item in str(regions).split(",") if item.strip()]
    mask = gaussians.flame_model.mask
    available = set(mask.v.keys())
    valid = [name for name in requested if name in available]
    if not valid:
        return torch.empty(0, dtype=torch.long, device=device), []
    ids = mask.get_vid_by_region(valid).long().unique().to(device=device)
    ids = ids[(ids >= 0) & (ids < int(vertex_count))]
    return ids, valid


def hard_cap_l2_(tensor: torch.Tensor, cap: float) -> None:
    if float(cap) <= 0.0:
        return
    with torch.no_grad():
        norm = tensor.norm()
        if float(norm.detach().cpu()) > float(cap):
            tensor.mul_(float(cap) / norm.clamp_min(1e-12))


def hard_cap_rows_(tensor: torch.Tensor, cap: float) -> None:
    if float(cap) <= 0.0:
        return
    with torch.no_grad():
        flat = tensor[0] if tensor.ndim == 3 else tensor
        norms = flat.norm(dim=-1, keepdim=True)
        flat.mul_(torch.clamp(float(cap) / norms.clamp_min(1e-12), max=1.0))


def build_region_face_mask(gaussians, faces: torch.Tensor, region_spec: str) -> tuple[torch.Tensor | None, list[str]]:
    requested = [item.strip() for item in str(region_spec).split(",") if item.strip()]
    if not requested:
        return None, []
    available = set(gaussians.flame_model.mask.v.keys())
    valid = [name for name in requested if name in available]
    if not valid:
        raise ValueError(f"No requested RGB face regions exist: {requested}")
    vertex_count = int(gaussians.verts.shape[-2])
    ids = gaussians.flame_model.mask.get_vid_by_region(valid).long().unique().to(device=faces.device)
    vertex_mask = torch.zeros(vertex_count, dtype=torch.bool, device=faces.device)
    vertex_mask[ids[(ids >= 0) & (ids < vertex_count)]] = True
    face_mask = vertex_mask[faces.long()].sum(dim=-1) >= 2
    return face_mask, valid


@torch.no_grad()
def render_region_pixel_mask(
    renderer,
    textured_mesh,
    render_v: torch.Tensor,
    cam,
    face_mask: torch.Tensor,
    dilate: int,
) -> torch.Tensor:
    render_mesh = CanonicalMVCTexturedMesh(
        v=render_v,
        f=textured_mesh.f,
        vt=textured_mesh.vt,
        ft=textured_mesh.ft,
        albedo=textured_mesh.albedo,
    ).auto_normal()
    h, w = int(cam.image_height), int(cam.image_width)
    render_h, render_w = ((h + 7) // 8) * 8, ((w + 7) // 8) * 8
    mvp = cam.full_proj_transform.T[None, ...].to(device=render_v.device, dtype=torch.float32)
    bg = torch.tensor([1.0, 1.0, 1.0], device=render_v.device)
    pkg = renderer(render_mesh, mvp, h=render_h, w=render_w, spp=1, bg_color=bg, shading_mode="albedo")
    pix = pkg["pix_to_face"][0, :h, :w].long()
    valid = pix > 0
    mask = torch.zeros((h, w), dtype=torch.float32, device=render_v.device)
    mask[valid] = face_mask[(pix[valid] - 1).clamp(0, face_mask.numel() - 1)].float()
    radius = max(0, int(dilate))
    if radius > 0:
        kernel = radius * 2 + 1
        mask = F.max_pool2d(mask[None, None], kernel_size=kernel, stride=1, padding=radius)[0, 0]
    return mask.unsqueeze(0).clamp(0.0, 1.0)


def main() -> None:
    args = parse_args()
    if (
        args.freeze_shape
        and args.freeze_static
        and args.optimize_mesh
        and args.freeze_texture
        and not args.eye_rigid_translation
    ):
        raise ValueError("All parameters are frozen")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ga_args, dataset, opt, _pipe = base.build_ga_args(args)
    gaussians = base.FlameGaussianModel(dataset.sh_degree, dataset.disable_flame_static_offset, dataset.not_finetune_flame_params)
    scene = base.Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    base.load_checkpoint(gaussians, opt, args.checkpoint, different_data=True)
    copied = base.copy_shape_static_from_vhap(gaussians, args.vhap_param)
    copied_motion = base.apply_single_motion_npz(gaussians, args.motion_npz, args.motion_fields)
    gaussians.select_mesh_by_timestep(int(args.ga_timestep))

    mv_items, selected_timestep = base.build_ga_scene_multiview_items(scene, ga_args)
    if len(mv_items) != 1:
        raise RuntimeError(f"Expected exactly one front camera, got {len(mv_items)}")
    _name, cam, _gt, _pose, _conf = mv_items[0]

    device = gaussians._xyz.device
    textured_mesh = base.canonical_mvc_load_textured_obj(args.texture_obj, device=device)
    if textured_mesh.vt is None or textured_mesh.ft is None:
        raise ValueError("Texture OBJ must contain UV coordinates and UV faces")
    textured_mesh.auto_normal()

    initial_render_v = base.current_render_vertices(gaussians, int(args.ga_timestep)).detach()
    target = base.load_rgb_tensor_resized(args.front_image, cam.image_width, cam.image_height).to(device=device)
    target_alpha = base.foreground_alpha_from_rgb(target, float(args.target_alpha_thr))

    depth_target = None
    depth_mask = None
    normal_target = None
    if args.depth_map:
        depth_target = base.load_gray_tensor_resized(args.depth_map, cam.image_width, cam.image_height, device=device)
        if args.depth_invert:
            depth_target = 1.0 - depth_target
    if args.depth_mask:
        depth_mask = base.load_gray_tensor_resized(args.depth_mask, cam.image_width, cam.image_height, device=device)
    if args.normal_map:
        normal_target = base.load_normal_tensor_resized(args.normal_map, cam.image_width, cam.image_height, device=device)
    if (depth_target is not None or normal_target is not None) and depth_mask is None:
        depth_mask = torch.ones((1, int(cam.image_height), int(cam.image_width)), device=device)

    renderer = base.TextureRenderer()
    tex_init = base.load_initial_texture(args.texture_obj, device=device, texture_size=int(args.texture_size))
    update_mask = None
    if args.texture_update_mask:
        update_mask = base.load_texture_update_mask(
            args.texture_update_mask,
            device=device,
            texture_hw=(int(tex_init.shape[0]), int(tex_init.shape[1])),
            blur=float(args.texture_update_mask_blur),
        )
    protect_mask = None
    if args.texture_protect_mask:
        protect_mask = base.load_texture_update_mask(
            args.texture_protect_mask,
            device=device,
            texture_hw=(int(tex_init.shape[0]), int(tex_init.shape[1])),
            blur=float(args.texture_protect_mask_blur),
        )
        base.save_texture(protect_mask.expand_as(tex_init), out_dir / "texture_protect_mask_vis.png")
        allowed = 1.0 - protect_mask
        update_mask = allowed if update_mask is None else update_mask * allowed
    if update_mask is not None:
        base.save_texture(update_mask.expand_as(tex_init), out_dir / "texture_update_mask_vis.png")

    rgb_region_face_mask, rgb_regions_used = build_region_face_mask(
        gaussians, textured_mesh.f.long(), args.rgb_face_regions
    )
    rgb_region_pixel_mask = None
    if rgb_region_face_mask is not None:
        rgb_region_pixel_mask = render_region_pixel_mask(
            renderer,
            textured_mesh,
            initial_render_v,
            cam,
            rgb_region_face_mask,
            int(args.rgb_face_region_dilate),
        )
        base.save_image(
            rgb_region_pixel_mask.detach().cpu().repeat(3, 1, 1),
            out_dir / "rgb_face_region_pixel_mask.png",
        )

    with torch.no_grad():
        before_pkg = base.render_grad(renderer, textured_mesh, initial_render_v, tex_init, cam, spp=int(args.spp))
        before_rgb = before_pkg["rgb"].detach()
        base.save_image(target_alpha.detach().cpu().repeat(3, 1, 1), out_dir / "target_alpha_from_front.png")
        if depth_target is not None and depth_mask is not None:
            base.save_depth_vis(depth_target, depth_mask, out_dir / "target_depth_vis.png")
        if normal_target is not None:
            base.save_image(normal_target.detach().cpu(), out_dir / "target_normal_vis.png")
        if depth_mask is not None:
            base.save_image(depth_mask.detach().cpu().repeat(3, 1, 1), out_dir / "target_depthnormal_mask.png")

    tex_param = torch.nn.Parameter(base.logit_from_rgb(tex_init))
    params: list[dict] = []
    if not args.freeze_texture:
        params.append({"params": [tex_param], "lr": float(args.lr), "name": "texture"})

    base_shape = gaussians.flame_param["shape"].detach().clone()
    base_static = gaussians.flame_param["static_offset"].detach().clone()
    delta_shape: torch.Tensor = torch.zeros_like(base_shape)
    delta_static: torch.Tensor = torch.zeros_like(base_static)
    eye_translation: torch.Tensor = torch.zeros((2, 3), dtype=base_static.dtype, device=device)
    left_eye_ids = torch.empty(0, dtype=torch.long, device=device)
    right_eye_ids = torch.empty(0, dtype=torch.long, device=device)
    if args.optimize_mesh:
        gaussians.flame_param["static_offset"] = base_static.requires_grad_(False)
        if not args.freeze_shape:
            delta_shape = torch.nn.Parameter(delta_shape)
            params.append({"params": [delta_shape], "lr": float(args.shape_lr), "name": "delta_shape"})
        if not args.freeze_static:
            delta_static = torch.nn.Parameter(delta_static)
            params.append({"params": [delta_static], "lr": float(args.static_lr), "name": "delta_static_offset"})
        if args.eye_rigid_translation:
            left_eye_ids, left_regions = build_anchor_ids(
                gaussians, "left_eyeball", int(initial_render_v.shape[0]), device
            )
            right_eye_ids, right_regions = build_anchor_ids(
                gaussians, "right_eyeball", int(initial_render_v.shape[0]), device
            )
            if not left_regions or not right_regions or not left_eye_ids.numel() or not right_eye_ids.numel():
                raise RuntimeError("Could not resolve left_eyeball/right_eyeball vertex regions")
            eye_translation = torch.nn.Parameter(eye_translation)
            params.append(
                {
                    "params": [eye_translation],
                    "lr": float(args.eye_translation_lr),
                    "name": "eye_rigid_translation",
                }
            )
        gaussians.flame_param["delta_static_offset"] = delta_static
    if not params:
        raise RuntimeError("No optimizable parameters")

    anchor_ids, anchor_regions = build_anchor_ids(
        gaussians, args.mesh_anchor_regions, int(initial_render_v.shape[0]), device
    )
    anchor_initial = initial_render_v[anchor_ids].detach() if int(anchor_ids.numel()) else None

    optimizer = torch.optim.Adam(params)
    history: list[dict] = []
    render_v_iter = initial_render_v
    for it in range(1, int(args.iters) + 1):
        optimizer.zero_grad(set_to_none=True)
        raw_tex = tex_init if args.freeze_texture else torch.sigmoid(tex_param)
        tex = tex_init * (1.0 - update_mask) + raw_tex * update_mask if update_mask is not None else raw_tex

        if args.optimize_mesh:
            gaussians.flame_param["shape"] = base_shape + delta_shape
            if args.eye_rigid_translation:
                rigid_delta = torch.zeros_like(base_static)
                rigid_delta[:, left_eye_ids, :] = eye_translation[0]
                rigid_delta[:, right_eye_ids, :] = eye_translation[1]
                delta_static_iter = delta_static + rigid_delta
            else:
                delta_static_iter = delta_static
            gaussians.flame_param["delta_static_offset"] = delta_static_iter
            render_v_iter = base.current_render_vertices(gaussians, int(args.ga_timestep))
        else:
            delta_static_iter = delta_static
            render_v_iter = initial_render_v

        pkg = base.render_grad(renderer, textured_mesh, render_v_iter, tex, cam, spp=int(args.spp))
        valid = base.erode_mask(pkg["alpha"], int(args.target_alpha_erode))
        rgb_valid = valid if rgb_region_pixel_mask is None else valid * rgb_region_pixel_mask
        rgb_loss = base.masked_mean(torch.abs(pkg["rgb"] - target), rgb_valid)
        prior = torch.mean(torch.abs(tex - tex_init))
        tv = base.texture_tv(tex)

        shape_reg = delta_shape.pow(2).mean()
        static_norm = delta_static_iter.norm(dim=-1)
        static_reg = delta_static_iter.abs().mean()
        static_smooth = base.static_laplacian_loss(gaussians, delta_static_iter)
        static_rigid = base.static_edge_rigid_loss(delta_static_iter, gaussians.faces)
        static_max_penalty = torch.relu(static_norm - float(args.max_static_norm)).pow(2).mean()
        mesh_anchor = torch.zeros((), device=device)
        if anchor_initial is not None and args.optimize_mesh:
            mesh_anchor = (render_v_iter[anchor_ids] - anchor_initial).pow(2).sum(dim=-1).mean()

        depth_loss = torch.zeros((), device=device)
        normal_loss = torch.zeros((), device=device)
        target_alpha_loss = torch.zeros((), device=device)
        if depth_target is not None and depth_mask is not None and "depth" in pkg:
            depth_loss = base.relative_depth_loss(
                pkg["depth"], depth_target, depth_mask * valid.detach(), args.depth_loss_mode
            )
        if normal_target is not None and depth_mask is not None and "normal" in pkg:
            normal_loss = base.normal_cosine_loss(pkg["normal"], normal_target, depth_mask * valid.detach())
        if float(args.target_alpha_weight) > 0.0:
            target_alpha_loss = torch.abs(pkg["alpha"] - target_alpha).mean()

        loss = (
            float(args.rgb_weight) * rgb_loss
            + float(args.depth_weight) * depth_loss
            + float(args.normal_weight) * normal_loss
            + float(args.target_alpha_weight) * target_alpha_loss
            + float(args.prior_weight) * prior
            + float(args.tv_weight) * tv
            + float(args.shape_reg_weight) * shape_reg
            + float(args.static_reg_weight) * static_reg
            + float(args.static_smooth_weight) * static_smooth
            + float(args.static_rigid_weight) * static_rigid
            + float(args.static_reg_weight) * 10.0 * static_max_penalty
            + float(args.mesh_anchor_weight) * mesh_anchor
        )
        loss.backward()
        optimizer.step()
        if isinstance(delta_shape, torch.nn.Parameter):
            hard_cap_l2_(delta_shape, float(args.max_shape_delta_norm))
        if args.hard_clamp_static and isinstance(delta_static, torch.nn.Parameter):
            hard_cap_rows_(delta_static, float(args.max_static_norm))
        if isinstance(eye_translation, torch.nn.Parameter):
            hard_cap_rows_(eye_translation, float(args.max_eye_translation))

        if it == 1 or it % int(args.save_every) == 0 or it == int(args.iters):
            record = {
                "iter": it,
                "loss": float(loss.detach().cpu()),
                "rgb": float(rgb_loss.detach().cpu()),
                "prior": float(prior.detach().cpu()),
                "tv": float(tv.detach().cpu()),
                "shape_delta_norm": float(delta_shape.detach().norm().cpu()),
                "shape_reg": float(shape_reg.detach().cpu()),
                "static_mean": float(delta_static_iter.detach().norm(dim=-1).mean().cpu()),
                "static_max": float(delta_static_iter.detach().norm(dim=-1).max().cpu()),
                "eye_translation": eye_translation.detach().cpu().tolist(),
                "static_reg": float(static_reg.detach().cpu()),
                "static_smooth": float(static_smooth.detach().cpu()),
                "static_rigid": float(static_rigid.detach().cpu()),
                "mesh_anchor": float(mesh_anchor.detach().cpu()),
                "depth": float(depth_loss.detach().cpu()),
                "normal": float(normal_loss.detach().cpu()),
                "target_alpha": float(target_alpha_loss.detach().cpu()),
            }
            history.append(record)
            print(json.dumps(record), flush=True)
            base.save_texture(tex.detach(), out_dir / f"texture_iter_{it:04d}.png")

    gaussians.flame_param["shape"] = (base_shape + delta_shape.detach())
    gaussians.flame_param["static_offset"] = base_static
    if args.eye_rigid_translation:
        rigid_delta = torch.zeros_like(base_static)
        rigid_delta[:, left_eye_ids, :] = eye_translation.detach()[0]
        rigid_delta[:, right_eye_ids, :] = eye_translation.detach()[1]
        delta_static = delta_static.detach() + rigid_delta
    else:
        delta_static = delta_static.detach()
    gaussians.flame_param["delta_static_offset"] = delta_static
    final_render_v = base.current_render_vertices(gaussians, int(args.ga_timestep)).detach()

    raw_final = tex_init.detach() if args.freeze_texture else torch.sigmoid(tex_param).detach()
    final_tex = tex_init * (1.0 - update_mask) + raw_final * update_mask if update_mask is not None else raw_final
    refined_texture = out_dir / "ga_front_refit_texture.png"
    refined_obj = out_dir / "ga_front_refit_mesh.obj"
    refined_mtl = out_dir / "ga_front_refit_mesh.mtl"
    refined_param = out_dir / "ga_front_refit_shape_static.npz"
    base.save_texture(final_tex, refined_texture)
    base.write_obj_with_texture(Path(args.texture_obj), refined_obj, refined_mtl, refined_texture.name)
    np.savez(
        refined_param,
        shape=gaussians.flame_param["shape"].detach().cpu().numpy(),
        static_offset=gaussians.get_total_static_offset().detach().cpu().numpy(),
    )

    with torch.no_grad():
        after_pkg = base.render_grad(renderer, textured_mesh, final_render_v, final_tex, cam, spp=int(args.spp))
        after_rgb = after_pkg["rgb"].detach().cpu().clamp(0, 1)
        after_alpha = after_pkg["alpha"].detach().cpu().clamp(0, 1)
        base.save_image(before_rgb.detach().cpu().clamp(0, 1), out_dir / "front_before.png")
        base.save_image(after_rgb, out_dir / "front_after.png")
        base.save_image(after_alpha, out_dir / "front_alpha.png")
        if "depth" in after_pkg and depth_mask is not None:
            base.save_depth_vis(after_pkg["depth"].detach(), depth_mask, out_dir / "front_after_depth_vis.png")
        if "normal" in after_pkg:
            base.save_image(after_pkg["normal"].detach().cpu(), out_dir / "front_after_normal_vis.png")
        base.make_front_sheet(target.detach().cpu(), before_rgb.detach().cpu(), after_rgb, after_alpha, out_dir / "front_refit_compare.png")

    anchor_displacement = {}
    if anchor_initial is not None:
        disp = (final_render_v[anchor_ids] - anchor_initial).norm(dim=-1)
        anchor_displacement = {
            "mean": float(disp.mean().cpu()),
            "max": float(disp.max().cpu()),
            "vertex_count": int(anchor_ids.numel()),
        }
    config = vars(args).copy()
    config.update(
        {
            "experiment": "ga_refit_eye_stable",
            "selected_timestep": selected_timestep,
            "copied_shape_static_norms": copied,
            "copied_motion_norms": copied_motion,
            "anchor_regions_used": anchor_regions,
            "rgb_face_regions_used": rgb_regions_used,
            "anchor_displacement": anchor_displacement,
            "mesh_delta_stats": {
                "delta_shape_norm": float(delta_shape.detach().norm().cpu()),
                "delta_static_mean": float(delta_static.detach().norm(dim=-1).mean().cpu()),
                "delta_static_max": float(delta_static.detach().norm(dim=-1).max().cpu()),
            },
            "refined_texture": str(refined_texture),
            "refined_obj": str(refined_obj),
            "refined_param": str(refined_param),
        }
    )
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "optimization_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[done] texture={refined_texture}")
    print(f"[done] obj={refined_obj}")
    print(f"[done] param={refined_param}")


if __name__ == "__main__":
    main()
