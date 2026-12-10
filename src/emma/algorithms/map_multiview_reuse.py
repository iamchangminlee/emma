"""Canonical-MVC multiview assembly shared by map stages."""

from __future__ import annotations

import os
from types import ModuleType
from typing import Any


parse_index_set: Any = None
iter_ga_scene_cameras_all_splits: Any = None
parse_ga_scene_camera_id: Any = None
parse_ga_scene_timestep: Any = None
load_ga_scene_motion_pose: Any = None
pick_reference_scene_camera: Any = None
build_minicam_from_saved_json: Any = None
load_rgb_tensor_resized: Any = None


class MapMultiviewReuseError(RuntimeError):
    """Raised when canonical multiview dependencies cannot be installed."""


def build_ga_scene_multiview_items(scene, args):
    extra_front_camera_json = str(getattr(args, "ga_mv_extra_front_camera_json", "") or "")
    raw_camera_ids = str(getattr(args, "ga_mv_camera_ids", "0-15") or "").strip()
    parsed_camera_ids = parse_index_set(raw_camera_ids)
    if parsed_camera_ids is None:
        camera_ids = [] if extra_front_camera_json and raw_camera_ids == "" else sorted(set(range(16)))
    else:
        camera_ids = sorted(parsed_camera_ids)
    front_ids = parse_index_set(getattr(args, "ga_mv_front_camera_ids", ""))
    if front_ids is None and not extra_front_camera_json:
        front_ids = parse_index_set(getattr(args, "canonical_mvc_front_indices", ""))
    if front_ids is None:
        front_ids = set() if extra_front_camera_json else {8}

    candidates = []
    for split_name, cam in iter_ga_scene_cameras_all_splits(scene):
        cam_id = parse_ga_scene_camera_id(cam)
        timestep = parse_ga_scene_timestep(cam)
        if cam_id is None or timestep is None:
            continue
        if cam_id in camera_ids:
            candidates.append((split_name, cam_id, timestep, cam))

    if not candidates and camera_ids:
        raise RuntimeError("No GA scene cameras matched --ga_mv_camera_ids")

    requested_timestep = int(getattr(args, "ga_mv_timestep", 0))
    if requested_timestep < 0:
        common = None
        for cam_id in camera_ids:
            ts = {t for _split, cid, t, _cam in candidates if cid == cam_id}
            common = ts if common is None else common.intersection(ts)
        if not common:
            raise RuntimeError(f"No common GA timestep for camera ids: {camera_ids}")
        selected_timestep = min(common)
    else:
        selected_timestep = requested_timestep

    by_id = {}
    split_rank = {"train": 0, "val": 1, "test": 2}
    for split_name, cam_id, timestep, cam in candidates:
        if timestep != selected_timestep:
            continue
        by_id.setdefault(cam_id, []).append((split_rank.get(split_name, 9), split_name, cam))

    missing = [cam_id for cam_id in camera_ids if cam_id not in by_id]
    if missing:
        raise RuntimeError(
            f"Missing GA scene cameras for timestep={selected_timestep}: {missing}. "
            "Use --ga_mv_timestep -1 to auto-select a common available timestep."
        )

    front_gt_path = str(getattr(args, "ga_mv_front_gt_path", "") or "")
    front_pose = load_ga_scene_motion_pose(
        getattr(args, "ga_mv_front_motion_npz", ""),
        getattr(args, "ga_mv_front_motion_fields", ""),
    )
    side_pose = load_ga_scene_motion_pose(
        getattr(args, "ga_mv_side_motion_npz", ""),
        getattr(args, "ga_mv_side_motion_fields", ""),
    )
    mv_items = []
    if extra_front_camera_json:
        if not os.path.exists(extra_front_camera_json):
            raise FileNotFoundError(f"--ga_mv_extra_front_camera_json not found: {extra_front_camera_json}")
        reference_cam = pick_reference_scene_camera(scene, selected_timestep)
        front_cam, front_image_from_json, front_name = build_minicam_from_saved_json(extra_front_camera_json, reference_cam)
        gt_path = front_gt_path or front_image_from_json
        if not gt_path or not os.path.exists(gt_path):
            raise FileNotFoundError(f"extra front target image not found: {gt_path}")
        gt = load_rgb_tensor_resized(gt_path, front_cam.image_width, front_cam.image_height)
        mv_items.append((f"extra_front_{front_name}.png", front_cam, gt, front_pose, None))
    for order_i, cam_id in enumerate(camera_ids):
        _, split_name, cam = sorted(by_id[cam_id], key=lambda x: x[0])[0]
        is_front = cam_id in front_ids
        gt_path = front_gt_path if (is_front and front_gt_path) else getattr(cam, "image_path", "")
        if is_front and front_gt_path and not os.path.exists(front_gt_path):
            raise FileNotFoundError(f"--ga_mv_front_gt_path not found: {front_gt_path}")
        if not gt_path or not os.path.exists(gt_path):
            raise FileNotFoundError(f"GA scene target image not found for camera {cam_id}: {gt_path}")
        gt = load_rgb_tensor_resized(gt_path, cam.image_width, cam.image_height)
        name = f"ga_cam_{cam_id:02d}_t{selected_timestep:05d}_{split_name}_{cam.image_name}.png"
        mv_items.append((name, cam, gt, side_pose, None))

    print(
        "[INFO] GA scene MV cameras: "
        f"timestep={selected_timestep}, camera_ids={camera_ids}, "
        f"front_ids={sorted(front_ids)}, extra_front={bool(extra_front_camera_json)}, "
        f"front_pose={bool(front_pose)}, side_pose={bool(side_pose)}, "
        f"front_gt={front_gt_path or 'scene image'}"
    )
    return mv_items, selected_timestep


DEPENDENCY_NAMES = (
    "os",
    "parse_index_set",
    "iter_ga_scene_cameras_all_splits",
    "parse_ga_scene_camera_id",
    "parse_ga_scene_timestep",
    "load_ga_scene_motion_pose",
    "pick_reference_scene_camera",
    "build_minicam_from_saved_json",
    "load_rgb_tensor_resized",
)


def install_canonical_multiview(detached: ModuleType) -> None:
    original = detached.build_ga_scene_multiview_items
    dependencies = {
        name: original.__globals__[name] for name in DEPENDENCY_NAMES
    }
    for name, value in dependencies.items():
        globals()[name] = value
    checks = {
        name: build_ga_scene_multiview_items.__globals__[name] is value
        for name, value in dependencies.items()
    }
    if not all(checks.values()):
        raise MapMultiviewReuseError(
            f"canonical multiview dependency mismatch: {checks}"
        )
    detached.build_ga_scene_multiview_items = build_ga_scene_multiview_items
    if detached.build_ga_scene_multiview_items is not build_ga_scene_multiview_items:
        raise MapMultiviewReuseError("canonical multiview identity mismatch")


__all__ = [
    "DEPENDENCY_NAMES",
    "MapMultiviewReuseError",
    "build_ga_scene_multiview_items",
    "install_canonical_multiview",
]
