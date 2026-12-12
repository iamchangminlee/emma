"""Load a FLAME-bound Gaussian checkpoint with its calibrated neutral views."""

from argparse import Namespace
from contextlib import contextmanager


def scene_cameras(scene, timestep, camera_ids):
    """Find each requested camera in train, validation, then test order."""
    from optimization_full_gs_confidence_canonical_mvc import (
        iter_ga_scene_cameras_all_splits, parse_ga_scene_camera_id,
        parse_ga_scene_timestep, parse_index_set,
    )

    cameras = {}
    for split, camera in iter_ga_scene_cameras_all_splits(scene):
        if parse_ga_scene_timestep(camera) == timestep:
            cameras.setdefault(parse_ga_scene_camera_id(camera), (split, camera))
    for camera_id in sorted(parse_index_set(camera_ids)):
        if camera_id not in cameras:
            raise ValueError(f"missing camera {camera_id} at timestep {timestep}")
        split, camera = cameras[camera_id]
        yield camera_id, split, camera


def calibrated_views(scene, args):
    """One calibrated portrait followed by the neutral GA cameras in ID order."""
    from optimization_full_gs_confidence_canonical_mvc import load_ga_scene_motion_pose
    from emma.algorithms.morphing.optimizer.views.cameras import (
        build_minicam_from_saved_json, pick_reference_scene_camera,
    )

    timestep = args.ga_timestep
    reference = pick_reference_scene_camera(scene, timestep)
    front, _, name = build_minicam_from_saved_json(args.front_camera_json, reference)
    front_pose = load_ga_scene_motion_pose(args.front_motion_npz, args.motion_fields)
    side_pose = load_ga_scene_motion_pose(args.side_motion_npz, args.motion_fields)

    # GaussianAvatar-Editor expects (name, camera, image, pose, confidence).
    views = [(f"extra_front_{name}.png", front, None, front_pose, None)]
    for camera_id, split, camera in scene_cameras(scene, timestep, args.camera_ids):
        name = f"ga_cam_{camera_id:02d}_t{timestep:05d}_{split}_{camera.image_name}.png"
        views.append((name, camera, None, side_pose, None))
    if len(views) != args.expected_view_count:
        raise ValueError(f"expected {args.expected_view_count} views, found {len(views)}")
    return views


def load_views(arguments: Namespace, *, expected_iteration=None):
    from emma.rendering.model import load_gaussian_model

    gaussians, scene = load_gaussian_model(
        checkpoint=arguments.checkpoint,
        source_path=arguments.source_path,
        out_dir=arguments.output_dir,
        vhap_param=arguments.vhap_param, expected_iteration=expected_iteration,
    )
    gaussians.select_mesh_by_timestep(arguments.ga_timestep)
    return gaussians, calibrated_views(scene, arguments), arguments.ga_timestep


@contextmanager
def posed_view(gaussians, timestep, pose):
    """Restore the neutral FLAME state even if a view fails to render."""
    from optimization_full_gs_confidence_canonical_mvc import (
        apply_view_flame_pose, restore_flame_pose, snapshot_flame_pose,
    )

    if pose is None:
        yield
        return
    snapshot = snapshot_flame_pose(gaussians, timestep)
    try:
        apply_view_flame_pose(gaussians, timestep, pose)
        yield
    finally:
        restore_flame_pose(gaussians, timestep, snapshot)


def visible_target(gaussians, camera, pipeline, renderer, mesh, thresholds):
    """Use mesh color only where the avatar and target share a reliable foreground."""
    import torch.nn.functional as functional
    from optimization_full_gs_confidence_canonical_mvc import (
        canonical_mvc_render_textured_mesh, render_gaussian_alpha_map,
    )

    alpha = render_gaussian_alpha_map(gaussians, camera, pipeline).detach().float().clamp(0, 1)
    target = canonical_mvc_render_textured_mesh(renderer, mesh, gaussians, camera)
    size = target["alpha"].shape[-2:]
    if alpha.shape[-2:] != size:
        alpha = functional.interpolate(alpha[None], size=size, mode="bilinear", align_corners=False)[0]
    valid = (target["alpha"][0] >= thresholds.mesh_fg_threshold) & (alpha[0] >= thresholds.current_alpha_threshold)
    margin = thresholds.boundary_margin
    if margin > 0:
        near_background = functional.max_pool2d(
            (~valid).float()[None, None], kernel_size=2 * margin + 1, stride=1, padding=margin,
        )
        valid = valid & (near_background[0, 0] == 0)
    return target["rgb"], valid


def color_targets(gaussians, views, states, base_state, pipeline, mesh_path, thresholds):
    """Cache visible texture samples for initializing or refining SH0."""
    import torch
    from local_renderer import Renderer
    from optimization_full_gs_confidence_canonical_mvc import canonical_mvc_load_textured_obj

    mesh = canonical_mvc_load_textured_obj(str(mesh_path), device=gaussians._xyz.device)
    renderer = Renderer()
    records = []
    with torch.no_grad():
        for (_, camera, _, pose, _), state in zip(views, states, strict=True):
            with cached_flame_pose_mesh_state(gaussians, state, base_state):
                target, valid = visible_target(gaussians, camera, pipeline, renderer, mesh, thresholds)
            records.append(dict(view=camera, pose=pose, target=target, valid=valid))
    return records


@contextmanager
def cached_flame_pose_mesh_state(gaussians, state, base_state):
    """Temporarily apply a cached state and restore the base on every exit."""

    from optimize_character import apply_cached_flame_mesh_state

    apply_cached_flame_mesh_state(gaussians, state)
    try:
        yield
    finally:
        apply_cached_flame_mesh_state(gaussians, base_state)
