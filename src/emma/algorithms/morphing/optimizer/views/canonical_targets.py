"""Render the source coverage and textured mesh targets for fitting views."""

from __future__ import annotations

import os

import torch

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


@torch.no_grad()
def precompute_canonical_mvc_targets(
    gaussians,
    mv_items,
    base_timestep,
    pipe,
    args,
    source_alpha_reference_gaussians=None,
):
    if not getattr(args, "use_canonical_mvc", False):
        return None

    targets = []
    front_count = 0
    mesh_rgb_mask_scores = canonical_mvc_load_gaussian_mask_scores(
        getattr(args, "canonical_mvc_mesh_rgb_gaussian_mask_path", ""),
        gaussians,
        "canonical MVC mesh RGB Gaussian trust mask",
        pad_value=float(getattr(args, "canonical_mvc_mesh_rgb_gaussian_mask_pad_value", 1.0)),
    )
    gaussians._canonical_mvc_mesh_rgb_mask_scores = (
        mesh_rgb_mask_scores.detach().clone() if mesh_rgb_mask_scores is not None else None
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
        else:
            source_alpha_preserve_scores = canonical_mvc_load_gaussian_mask_scores(
                getattr(args, "canonical_mvc_src_pres_gaussian_mask_path", ""),
                gaussians, "canonical MVC src_pres Gaussian mask", pad_value=0.0,
            )
    textured_mesh = None
    textured_renderer = None
    textured_obj_path = str(getattr(args, "canonical_mvc_textured_mesh_obj", "") or "")
    per_view_vhap_root = str(getattr(args, "canonical_mvc_textured_mesh_per_view_vhap_root", "") or "")
    per_view_vhap_fits = {}
    mesh_rgb_weight = float(getattr(args, "canonical_mvc_mesh_rgb_weight", 0.0))
    mesh_target_active = (
        mesh_rgb_weight > 0.0
        or float(getattr(args, "canonical_mvc_mesh_sil_weight", 0.0)) > 0.0
        or float(getattr(args, "canonical_mvc_mesh_edge_weight", 0.0)) > 0.0
        or float(getattr(args, "canonical_mvc_mesh_deficit_weight", 0.0)) > 0.0
        or float(getattr(args, "canonical_mvc_mesh_deficit_rgb_weight", 0.0)) > 0.0
        or float(getattr(args, "canonical_mvc_mesh_extra_weight", 0.0)) > 0.0
        or float(getattr(args, "canonical_mvc_mesh_outside_weight", 0.0)) > 0.0
        or float(getattr(args, "canonical_mvc_mesh_alpha_fill_weight", 0.0)) > 0.0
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
    for view_i, (name, cam, _, pose, _) in enumerate(mv_items):
        pose_snapshot = (
            snapshot_flame_pose(gaussians, base_timestep)
            if gaussians.binding is not None and pose is not None
            else None
        )
        if gaussians.binding is not None:
            apply_view_flame_pose(gaussians, base_timestep, pose)

        alpha = render_gaussian_alpha_map(gaussians, cam, pipe).detach().clamp(0.0, 1.0)
        is_front = canonical_mvc_is_front(view_i, name, args)
        front_count += int(is_front)
        source_alpha = None
        if source_alpha_floor_active and source_alpha_reference_gaussians is not None:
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
            if ref_pose_snapshot is not None:
                restore_flame_pose(source_alpha_reference_gaussians, base_timestep, ref_pose_snapshot)

        target = {
            "alpha": alpha.detach().cpu().half(),
            "is_front": is_front,
        }
        if source_alpha is not None:
            target["source_alpha"] = source_alpha.detach().cpu().half()
        if source_alpha_preserve_scores is not None:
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
        if bound_mesh_alpha_renderer is not None:
            bound_alpha = render_current_bound_mesh_alpha(bound_mesh_alpha_renderer, gaussians, cam)
            if bound_alpha is not None:
                target["mesh_alpha"] = bound_alpha.detach().cpu().half()
        targets.append(target)

        if pose_snapshot is not None:
            restore_flame_pose(gaussians, base_timestep, pose_snapshot)

    print(
        "[INFO] Canonical MVC targets: "
        f"views={len(targets)}, front={front_count}, monitors={len(targets) - front_count}, "
        f"front_photo={float(args.canonical_mvc_front_photo_weight):.3f}, "
        f"side_photo={float(args.canonical_mvc_side_photo_weight):.3f}, "
        f"mesh_rgb={mesh_rgb_weight:.3f}"
    )
    return targets


__all__ = ["precompute_canonical_mvc_targets"]
