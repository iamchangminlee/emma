"""canonical-MVC target-cache precomputation for Optimizer."""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F

from emma.algorithms.editability.source.hair_render import render_current_bound_mesh_alpha
from emma.algorithms.morphing.objectives.multiview.loss import render_gaussian_alpha_map
from emma.algorithms.morphing.objectives.multiview.masks import (
    canonical_mvc_is_front,
    canonical_mvc_load_gaussian_mask_scores,
)
from emma.algorithms.morphing.objectives.multiview.mesh import (
    canonical_mvc_load_textured_obj,
    canonical_mvc_project_gaussian_scores,
    canonical_mvc_render_textured_mesh,
)
from emma.algorithms.morphing.optimizer.rig.pose import (
    apply_view_flame_pose,
    restore_flame_pose,
    snapshot_flame_pose,
)
from emma.algorithms.morphing.optimizer.views.cameras import (
    canonical_mvc_collect_per_view_vhap_fits,
    canonical_mvc_lookup_per_view_vhap_fit,
)
from emma.algorithms.morphing.optimizer.views.gaussian_render import render
from emma.algorithms.morphing.optimizer.views.targets import (
    canonical_mvc_build_front_focus_mask,
    canonical_mvc_load_external_teacher_target,
    canonical_mvc_load_front_flow_face_scores,
)
from optimize_character import canonical_mvc_project_front_flow


@torch.no_grad()
def canonical_mvc_prepare_depth(depth, target_hw, device, dtype):
    if depth is None:
        return None, None
    depth = depth.to(device=device, dtype=dtype)
    if depth.dim() == 2:
        depth = depth.unsqueeze(0)
    elif depth.dim() == 3 and depth.shape[0] != 1:
        depth = depth[:1]
    elif depth.dim() == 4:
        depth = depth[0, :1]
    if depth.shape[-2:] != target_hw:
        finite = torch.isfinite(depth).to(dtype=dtype)
        safe = torch.where(torch.isfinite(depth), depth, torch.zeros_like(depth))
        safe = F.interpolate(safe.unsqueeze(0), size=target_hw, mode="nearest").squeeze(0)
        finite = F.interpolate(finite.unsqueeze(0), size=target_hw, mode="nearest").squeeze(0) > 0.5
        return safe, finite.to(dtype=dtype)
    finite = torch.isfinite(depth)
    depth = torch.where(finite, depth, torch.zeros_like(depth))
    return depth, finite.to(dtype=dtype)


def canonical_mvc_depth_to_normal(depth, valid_mask=None):
    if depth is None:
        return None
    if depth.dim() == 2:
        depth = depth.unsqueeze(0)
    depth = depth[:1]
    d = torch.where(torch.isfinite(depth), depth, torch.zeros_like(depth))
    padded = F.pad(d.unsqueeze(0), (1, 1, 1, 1), mode="replicate").squeeze(0)
    dzdx = 0.5 * (padded[:, 1:-1, 2:] - padded[:, 1:-1, :-2])
    dzdy = 0.5 * (padded[:, 2:, 1:-1] - padded[:, :-2, 1:-1])
    normal = torch.cat([-dzdx, -dzdy, torch.ones_like(d)], dim=0)
    normal = F.normalize(normal, dim=0, eps=1e-6)
    if valid_mask is not None:
        if valid_mask.dim() == 2:
            valid_mask = valid_mask.unsqueeze(0)
        normal = normal * valid_mask[:1].to(device=normal.device, dtype=normal.dtype)
    return normal.clamp(-1.0, 1.0)


def precompute_canonical_mvc_targets(
    gaussians,
    mv_items,
    base_timestep,
    pipe,
    background,
    args,
    source_alpha_reference_gaussians=None,
):
    if not getattr(args, "use_canonical_mvc", False):
        return None

    targets = []
    front_count = 0
    front_focus_means = []
    front_flow_scores = canonical_mvc_load_front_flow_face_scores(gaussians, args)
    deform_boundary_active = (
        float(getattr(args, "canonical_mvc_deform_boundary_edge_weight", 0.0)) > 0.0
        or float(getattr(args, "canonical_mvc_deform_boundary_tv_weight", 0.0)) > 0.0
    )
    mesh_rgb_mask_scores = canonical_mvc_load_gaussian_mask_scores(
        getattr(args, "canonical_mvc_mesh_rgb_gaussian_mask_path", ""),
        gaussians,
        "canonical MVC mesh RGB Gaussian trust mask",
        pad_value=float(getattr(args, "canonical_mvc_mesh_rgb_gaussian_mask_pad_value", 1.0)),
    )
    gaussians._canonical_mvc_mesh_rgb_mask_scores = (
        mesh_rgb_mask_scores.detach().clone() if mesh_rgb_mask_scores is not None else None
    )
    material_rgb_weight = float(getattr(args, "canonical_mvc_material_rgb_weight", 0.0))
    material_rgb_mask_scores = None
    if material_rgb_weight > 0.0:
        material_rgb_mask_scores = canonical_mvc_load_gaussian_mask_scores(
            getattr(args, "canonical_mvc_material_rgb_gaussian_mask_path", ""),
            gaussians,
            "canonical MVC material RGB Gaussian color mask",
            pad_value=float(getattr(args, "canonical_mvc_material_rgb_gaussian_mask_pad_value", 1.0)),
        )
    src_pres_scores = None
    src_pres_path = str(getattr(args, "canonical_mvc_src_pres_gaussian_mask_path", "") or "")
    if src_pres_path:
        src_pres_scores = canonical_mvc_load_gaussian_mask_scores(
            src_pres_path,
            gaussians,
            "canonical MVC src_pres Gaussian mask",
            pad_value=0.0,
        )
    if bool(getattr(args, "gaussian_route_uniform_target_weights", False)) and mesh_rgb_mask_scores is not None:
        if src_pres_scores is None:
            raise RuntimeError("Uniform target weights require the src_pres map for the image-space target mask")
        active = (1.0 - src_pres_scores).clamp(0.0, 1.0)
        active_sum = active.sum().clamp_min(1.0e-8)
        mean_app = (active * mesh_rgb_mask_scores).sum() / active_sum
        mesh_rgb_mask_scores = (active * mean_app).detach()
        gaussians._canonical_mvc_mesh_rgb_mask_scores = mesh_rgb_mask_scores.clone()
        print(
            f"[UNIFORM_TARGET_WEIGHTS] image_mask_mean_app={float(mean_app):.6f} "
            f"active_mass={float(active_sum):.2f}"
        )

    source_alpha_floor_active = float(getattr(args, "canonical_mvc_source_alpha_floor_weight", 0.0)) > 0.0
    source_alpha_preserve_scores = None
    if source_alpha_floor_active:
        source_alpha_preserve_path = str(getattr(args, "canonical_mvc_source_alpha_preserve_gaussian_mask_path", "") or "")
        if source_alpha_preserve_path:
            source_alpha_preserve_scores = canonical_mvc_load_gaussian_mask_scores(
                source_alpha_preserve_path,
                gaussians,
                "canonical MVC source alpha coverage Gaussian mask",
                pad_value=0.0,
            )
        elif src_pres_scores is not None:
            source_alpha_preserve_scores = src_pres_scores
    source_rgb_weight = float(getattr(args, "canonical_mvc_source_rgb_weight", 0.0))
    source_rgb_alpha_floor_weight = float(getattr(args, "canonical_mvc_source_rgb_alpha_floor_weight", 0.0))
    source_rgb_active = source_rgb_weight > 0.0 or source_rgb_alpha_floor_weight > 0.0
    source_rgb_mask_scores = None
    if source_rgb_active:
        source_rgb_path = str(getattr(args, "canonical_mvc_source_rgb_gaussian_mask_path", "") or "")
        if source_rgb_path:
            source_rgb_mask_scores = canonical_mvc_load_gaussian_mask_scores(
                source_rgb_path,
                gaussians,
                "canonical MVC source RGB/src_pres Gaussian mask",
                pad_value=0.0,
            )
        elif src_pres_scores is not None:
            source_rgb_mask_scores = src_pres_scores
    alpha_threshold = float(getattr(args, "canonical_mvc_alpha_threshold", 0.02))
    textured_mesh = None
    textured_renderer = None
    textured_obj_path = str(getattr(args, "canonical_mvc_textured_mesh_obj", "") or "")
    per_view_vhap_root = str(getattr(args, "canonical_mvc_textured_mesh_per_view_vhap_root", "") or "")
    per_view_vhap_fits = {}
    mesh_rgb_weight = float(getattr(args, "canonical_mvc_mesh_rgb_weight", 0.0))
    mesh_target_active = (
        mesh_rgb_weight > 0.0
        or material_rgb_weight > 0.0
        or float(getattr(args, "canonical_mvc_mesh_sil_weight", 0.0)) > 0.0
        or float(getattr(args, "canonical_mvc_mesh_edge_weight", 0.0)) > 0.0
        or float(getattr(args, "canonical_mvc_mesh_deficit_weight", 0.0)) > 0.0
        or float(getattr(args, "canonical_mvc_mesh_deficit_rgb_weight", 0.0)) > 0.0
        or float(getattr(args, "canonical_mvc_mesh_extra_weight", 0.0)) > 0.0
        or float(getattr(args, "canonical_mvc_mesh_outside_weight", 0.0)) > 0.0
        or float(getattr(args, "canonical_mvc_mesh_alpha_fill_weight", 0.0)) > 0.0
        or deform_boundary_active
    )
    if mesh_target_active and (textured_obj_path or per_view_vhap_root):
        from local_renderer import Renderer as CanonicalMVCTextureRenderer
        textured_renderer = CanonicalMVCTextureRenderer()

    mesh_alpha_source = str(getattr(args, "canonical_mvc_mesh_alpha_source", "textured"))
    bound_mesh_alpha_renderer = None
    if mesh_target_active and mesh_alpha_source == "current_bound_mesh":
        from mesh_renderer import NVDiffRenderer
        bound_mesh_alpha_renderer = NVDiffRenderer()
        print("[INFO] Canonical MVC mesh alpha source: current GS-bound mesh renderer")

    if per_view_vhap_root and mesh_target_active:
        per_view_vhap_fits = canonical_mvc_collect_per_view_vhap_fits(per_view_vhap_root)
        print(
            f"[INFO] Loaded per-view VHAP textured mesh fit map: "
            f"root={per_view_vhap_root}, views={len(per_view_vhap_fits)}"
        )
        if per_view_vhap_fits:
            preview = ", ".join(f"{k}:{os.path.basename(v['run'])}" for k, v in sorted(per_view_vhap_fits.items())[:6])
            print(f"[INFO] Per-view VHAP fit preview: {preview}")

    if textured_obj_path and mesh_target_active:
        textured_mesh = canonical_mvc_load_textured_obj(textured_obj_path, device=gaussians._xyz.device)
        textured_mesh.auto_normal()
        print(
            f"[INFO] Loaded canonical textured mesh prior: obj={textured_obj_path}, "
            f"v={tuple(textured_mesh.v.shape)}, f={tuple(textured_mesh.f.shape)}, "
            f"vt={None if textured_mesh.vt is None else tuple(textured_mesh.vt.shape)}, "
            f"ft={None if textured_mesh.ft is None else tuple(textured_mesh.ft.shape)}, "
            f"albedo={None if textured_mesh.albedo is None else tuple(textured_mesh.albedo.shape)}"
        )
    for view_i, (name, cam, _gt, pose, _conf) in enumerate(mv_items):
        pose_snapshot = (
            snapshot_flame_pose(gaussians, base_timestep)
            if gaussians.binding is not None and pose is not None
            else None
        )
        if gaussians.binding is not None:
            apply_view_flame_pose(gaussians, base_timestep, pose)

        pkg = render(cam, gaussians, pipe, background)
        rgb = torch.clamp(pkg["render"], 0.0, 1.0).detach()
        alpha = render_gaussian_alpha_map(gaussians, cam, pipe).detach().clamp(0.0, 1.0)
        depth, finite = canonical_mvc_prepare_depth(
            pkg.get("depth", None),
            rgb.shape[-2:],
            device=rgb.device,
            dtype=rgb.dtype,
        )
        if depth is not None:
            depth_mask = (finite > 0.5) & (alpha > alpha_threshold)
            normal = canonical_mvc_depth_to_normal(depth, depth_mask.to(dtype=rgb.dtype)).detach()
        else:
            depth_mask = None
            normal = None

        is_front = canonical_mvc_is_front(view_i, name, args)
        front_count += int(is_front)
        front_focus = None
        front_flow = None
        if is_front and front_flow_scores is not None:
            front_flow = canonical_mvc_project_front_flow(
                gaussians,
                cam,
                front_flow_scores,
                _gt.shape[-2:],
                args,
                pipe=pipe,
            )
            front_focus = canonical_mvc_build_front_focus_mask(_gt, alpha, front_flow, args)
            if front_focus is not None:
                front_focus_means.append(float(front_focus.mean().item()))

        source_alpha = alpha
        source_rgb_black = None
        source_reference_active = source_alpha_floor_active or source_rgb_active
        if source_reference_active and source_alpha_reference_gaussians is not None:
            ref_pose_snapshot = (
                snapshot_flame_pose(source_alpha_reference_gaussians, base_timestep)
                if source_alpha_reference_gaussians.binding is not None and pose is not None
                else None
            )
            if source_alpha_reference_gaussians.binding is not None:
                if pose is not None:
                    apply_view_flame_pose(source_alpha_reference_gaussians, base_timestep, pose)
                else:
                    source_alpha_reference_gaussians.select_mesh_by_timestep(base_timestep)
            source_alpha = render_gaussian_alpha_map(
                source_alpha_reference_gaussians,
                cam,
                pipe,
            ).detach().clamp(0.0, 1.0)
            if source_rgb_active:
                black_bg = torch.zeros_like(background)
                source_rgb_black = torch.clamp(
                    render(cam, source_alpha_reference_gaussians, pipe, black_bg)["render"],
                    0.0,
                    1.0,
                ).detach()
            if ref_pose_snapshot is not None:
                restore_flame_pose(source_alpha_reference_gaussians, base_timestep, ref_pose_snapshot)

        target = {
            "rgb": rgb.detach().cpu().half(),
            "alpha": alpha.detach().cpu().half(),
            "source_alpha": source_alpha.detach().cpu().half(),
            "is_front": is_front,
            "name": name,
        }
        if source_alpha_floor_active and source_alpha_preserve_scores is not None:
            source_alpha_preserve = canonical_mvc_project_gaussian_scores(
                gaussians,
                cam,
                source_alpha_preserve_scores,
                alpha.shape[-2:],
                args,
                pipe=pipe,
                prefix="canonical_mvc_source_alpha_preserve",
            )
            if source_alpha_preserve is not None:
                target["source_alpha_preserve"] = source_alpha_preserve.detach().cpu().half()
        if source_rgb_black is not None:
            target["source_rgb_black"] = source_rgb_black.detach().cpu().half()
        if source_rgb_active and source_rgb_mask_scores is not None:
            source_rgb_mask = canonical_mvc_project_gaussian_scores(
                gaussians,
                cam,
                source_rgb_mask_scores,
                alpha.shape[-2:],
                args,
                pipe=pipe,
                prefix="canonical_mvc_source_rgb_mask",
            )
            if source_rgb_mask is not None:
                target["source_rgb_mask"] = source_rgb_mask.detach().cpu().half()
        teacher_pkg = canonical_mvc_load_external_teacher_target(view_i, name, rgb, args)
        if teacher_pkg is not None:
            target.update(teacher_pkg)
        active_textured_mesh = textured_mesh
        requested_mesh_camera_mode = str(getattr(args, "canonical_mvc_textured_mesh_camera_mode", "current"))
        mesh_camera_mode = requested_mesh_camera_mode
        active_vhap_camera_npz = str(getattr(args, "canonical_mvc_textured_mesh_vhap_camera_npz", ""))
        active_use_obj_vertices = bool(getattr(args, "canonical_mvc_textured_mesh_use_obj_vertices", False))
        if requested_mesh_camera_mode == "front_vhap_tracker_else_current":
            if is_front:
                mesh_camera_mode = "vhap_tracker"
                active_use_obj_vertices = True
            else:
                mesh_camera_mode = "current"
                active_use_obj_vertices = False
        per_view_fit = canonical_mvc_lookup_per_view_vhap_fit(per_view_vhap_fits, name)
        if per_view_fit is not None:
            active_vhap_camera_npz = per_view_fit["npz"]
            if mesh_camera_mode in ("vhap_local", "vhap_tracker"):
                active_textured_mesh = canonical_mvc_load_textured_obj(per_view_fit["obj"], device=gaussians._xyz.device)
                active_textured_mesh.auto_normal()
                active_use_obj_vertices = True
        mesh_screen_scale = float(getattr(args, "canonical_mvc_textured_mesh_screen_scale", 1.0))
        mesh_screen_tx = float(getattr(args, "canonical_mvc_textured_mesh_screen_tx", 0.0))
        mesh_screen_ty = float(getattr(args, "canonical_mvc_textured_mesh_screen_ty", 0.0))
        if is_front and bool(getattr(args, "canonical_mvc_textured_mesh_use_front_screen", False)):
            mesh_screen_scale = float(getattr(args, "canonical_mvc_textured_mesh_front_screen_scale", mesh_screen_scale))
            mesh_screen_tx = float(getattr(args, "canonical_mvc_textured_mesh_front_screen_tx", mesh_screen_tx))
            mesh_screen_ty = float(getattr(args, "canonical_mvc_textured_mesh_front_screen_ty", mesh_screen_ty))

        mesh_rgb_pkg = canonical_mvc_render_textured_mesh(
            textured_renderer,
            active_textured_mesh,
            gaussians,
            cam,
            bg_white=bool(getattr(args, "white_background", True)),
            spp=int(getattr(args, "canonical_mvc_textured_mesh_spp", 1)),
            use_obj_vertices=active_use_obj_vertices,
            camera_mode=mesh_camera_mode,
            vhap_camera_npz=active_vhap_camera_npz,
            vhap_reference_npz=str(getattr(args, "canonical_mvc_textured_mesh_vhap_reference_npz", "")),
            vhap_transform_json=str(getattr(args, "canonical_mvc_textured_mesh_vhap_transform_json", "")),
            vhap_transform_frame_index=int(getattr(args, "canonical_mvc_textured_mesh_vhap_transform_frame_index", 0)),
            crop_mode=str(getattr(args, "canonical_mvc_textured_mesh_crop_mode", "topleft")),
            screen_scale=mesh_screen_scale,
            screen_tx=mesh_screen_tx,
            screen_ty=mesh_screen_ty,
        )
        if mesh_rgb_pkg is not None:
            target["mesh_rgb"] = mesh_rgb_pkg["rgb"].detach().cpu().half()
            target["mesh_alpha"] = mesh_rgb_pkg["alpha"].detach().cpu().half()
            target["mesh_uses_obj_vertices"] = active_use_obj_vertices
            target["mesh_camera_mode"] = mesh_camera_mode
            try:
                current_mesh_pkg = canonical_mvc_render_textured_mesh(
                    textured_renderer,
                    active_textured_mesh,
                    gaussians,
                    cam,
                    bg_white=bool(getattr(args, "white_background", True)),
                    spp=int(getattr(args, "canonical_mvc_textured_mesh_spp", 1)),
                    use_obj_vertices=False,
                    camera_mode=mesh_camera_mode,
                    vhap_camera_npz=active_vhap_camera_npz,
                    vhap_reference_npz=str(getattr(args, "canonical_mvc_textured_mesh_vhap_reference_npz", "")),
                    vhap_transform_json=str(getattr(args, "canonical_mvc_textured_mesh_vhap_transform_json", "")),
                    vhap_transform_frame_index=int(getattr(args, "canonical_mvc_textured_mesh_vhap_transform_frame_index", 0)),
                    crop_mode=str(getattr(args, "canonical_mvc_textured_mesh_crop_mode", "topleft")),
                    screen_scale=mesh_screen_scale,
                    screen_tx=mesh_screen_tx,
                    screen_ty=mesh_screen_ty,
                )
                if current_mesh_pkg is not None and "alpha" in current_mesh_pkg:
                    target["current_mesh_alpha"] = current_mesh_pkg["alpha"].detach().cpu().half()
            except Exception as exc:
                print(f"[WARN] Current-bound mesh alpha target disabled for {name}: {exc}")
            if deform_boundary_active and front_flow_scores is not None:
                deform_flow = canonical_mvc_project_front_flow(
                    gaussians,
                    cam,
                    front_flow_scores,
                    mesh_rgb_pkg["alpha"].shape[-2:],
                    args,
                    pipe=pipe,
                )
                if deform_flow is not None:
                    target["deform_flow"] = deform_flow.detach().cpu().half()
            mesh_rgb_mask = canonical_mvc_project_gaussian_scores(
                gaussians,
                cam,
                mesh_rgb_mask_scores,
                mesh_rgb_pkg["rgb"].shape[-2:],
                args,
                pipe=pipe,
                prefix="canonical_mvc_mesh_rgb_mask",
            )
            if mesh_rgb_mask is not None:
                target["mesh_rgb_mask"] = mesh_rgb_mask.detach().cpu().half()
            if material_rgb_weight > 0.0 and material_rgb_mask_scores is not None:
                material_rgb_mask = canonical_mvc_project_gaussian_scores(
                    gaussians,
                    cam,
                    material_rgb_mask_scores,
                    mesh_rgb_pkg["rgb"].shape[-2:],
                    args,
                    pipe=pipe,
                    prefix="canonical_mvc_material_rgb_mask",
                )
                if material_rgb_mask is not None:
                    target["material_rgb_mask"] = material_rgb_mask.detach().cpu().half()
        if bound_mesh_alpha_renderer is not None:
            bound_alpha = render_current_bound_mesh_alpha(bound_mesh_alpha_renderer, gaussians, cam)
            if bound_alpha is not None:
                target["mesh_alpha_bound"] = bound_alpha.detach().cpu().half()
                target["mesh_alpha"] = bound_alpha.detach().cpu().half()
        if front_flow is not None:
            target["front_flow"] = front_flow.detach().cpu().half()
        if front_focus is not None:
            target["front_focus"] = front_focus.detach().cpu().half()
        if depth is not None:
            target["depth"] = depth.detach().cpu().float()
            target["depth_mask"] = depth_mask.detach().cpu().half()
            target["normal"] = normal.detach().cpu().half()
        targets.append(target)

        if pose_snapshot is not None:
            restore_flame_pose(gaussians, base_timestep, pose_snapshot)

    print(
        "[INFO] Canonical MVC targets: "
        f"views={len(targets)}, front={front_count}, monitors={len(targets) - front_count}, "
        f"front_photo={float(args.canonical_mvc_front_photo_weight):.3f}, "
        f"side_photo={float(args.canonical_mvc_side_photo_weight):.3f}, "
        f"sil={float(args.canonical_mvc_sil_weight):.3f}, "
        f"depth={float(args.canonical_mvc_depth_weight):.3f}, "
        f"normal={float(args.canonical_mvc_normal_weight):.3f}, "
        f"rgb={float(args.canonical_mvc_rgb_weight):.3f}, "
        f"mesh_rgb={float(getattr(args, 'canonical_mvc_mesh_rgb_weight', 0.0)):.3f}, "
        f"material_rgb={float(getattr(args, 'canonical_mvc_material_rgb_weight', 0.0)):.3f}, "
        f"source_rgb={float(getattr(args, 'canonical_mvc_source_rgb_weight', 0.0)):.3f}, "
        f"source_rgb_alpha={float(getattr(args, 'canonical_mvc_source_rgb_alpha_floor_weight', 0.0)):.3f}"
    )
    if front_focus_means:
        print(
            "[INFO] Canonical MVC front focus masks: "
            f"count={len(front_focus_means)}, mean={np.mean(front_focus_means):.4f}, "
            f"min={min(front_focus_means):.4f}, max={max(front_focus_means):.4f}"
        )
    return targets


__all__ = ["precompute_canonical_mvc_targets"]
