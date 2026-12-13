"""Load a FLAME-bound Gaussian checkpoint with its calibrated neutral views."""

import json
from argparse import Namespace
from contextlib import contextmanager
from pathlib import Path


def scene_images(root, timestep, *, check_files=False):
    """Index cameras by split metadata. GaussianAvatar-Editor keeps the image path but drops camera_index."""
    root = Path(root).resolve()

    def scene_file(name):
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"expected a relative path inside the tracked scene, got {name!r}")
        path = root / relative
        if check_files and (not path.is_file() or not path.resolve().is_relative_to(root)):
            raise ValueError(f"missing or external scene file: {path}")
        return path

    images = {}
    for split in ("train", "val", "test"):
        path = scene_file(f"transforms_{split}.json")
        try:
            for frame in json.loads(path.read_text())["frames"]:
                if check_files:
                    scene_file(frame["flame_param_path"])
                elif frame["timestep_index"] != timestep:
                    continue
                name = frame["file_path"]
                # Match readCamerasFromTransforms when a split omits the extension.
                image = scene_file(name if ".png" in name else name + ".png")
                if frame["timestep_index"] != timestep:
                    continue
                index = frame["camera_index"]
                if type(index) is not int or index < 0 or index in images or image in images.values():
                    raise ValueError(f"invalid or duplicate camera {index} or image {image} at timestep {timestep}")
                images[index] = image
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"invalid scene split {path}: {error}") from error
    return images


def scene_cameras(scene, source_path, timestep, camera_ids):
    """Match calibrated views by image path even when the loader shuffles or combines splits."""
    from optimization_full_gs_confidence_canonical_mvc import iter_ga_scene_cameras_all_splits, parse_index_set

    images = scene_images(source_path, timestep)
    cameras = {
        Path(cam.image_path): (split, cam)
        for split, cam in iter_ga_scene_cameras_all_splits(scene)
        if cam.timestep == timestep
    }
    for camera_id in sorted(parse_index_set(camera_ids)):
        if images.get(camera_id) not in cameras:
            raise ValueError(f"missing camera {camera_id} at timestep {timestep}")
        split, camera = cameras[images[camera_id]]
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
    for camera_id, split, camera in scene_cameras(scene, args.source_path, timestep, args.camera_ids):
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
