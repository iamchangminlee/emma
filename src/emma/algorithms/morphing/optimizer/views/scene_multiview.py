"""Qualified GA-scene multiview assembly for RouteCore."""

from __future__ import annotations

import os
import time

from emma.algorithms.morphing.objectives.multiview.masks import parse_index_set
from emma.algorithms.morphing.optimizer.rig.pose import load_ga_scene_motion_pose
from emma.algorithms.morphing.optimizer.views.cameras import (
    build_minicam_from_saved_json,
    find_ga_scene_external_gt_path,
    iter_ga_scene_cameras_all_splits,
    parse_ga_scene_camera_id,
    parse_ga_scene_timestep,
    pick_reference_scene_camera,
)
from emma.algorithms.morphing.optimizer.views.targets import load_rgb_tensor_resized




def build_ga_scene_multiview_items(scene, args):
    timing_start = time.perf_counter()
    extra_front_camera_json = str(
        getattr(args, "ga_mv_extra_front_camera_json", "") or ""
    )
    raw_camera_ids = str(getattr(args, "ga_mv_camera_ids", "0-15") or "").strip()
    parsed_camera_ids = parse_index_set(raw_camera_ids)
    if parsed_camera_ids is None:
        camera_ids = (
            [] if extra_front_camera_json and raw_camera_ids == "" else list(range(16))
        )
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
    timing_candidates = time.perf_counter()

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
    timing_poses = time.perf_counter()
    external_gt_root = str(getattr(args, "gt_root_dir", "") or "")
    external_count = 0
    target_debug = []
    mv_items = []
    if extra_front_camera_json:
        if not os.path.exists(extra_front_camera_json):
            raise FileNotFoundError(
                f"--ga_mv_extra_front_camera_json not found: {extra_front_camera_json}"
            )
        reference_cam = pick_reference_scene_camera(scene, selected_timestep)
        front_cam, front_image_from_json, front_name = build_minicam_from_saved_json(
            extra_front_camera_json, reference_cam
        )
        gt_path = front_gt_path or front_image_from_json
        if not gt_path or not os.path.exists(gt_path):
            raise FileNotFoundError(f"extra front target image not found: {gt_path}")
        gt = load_rgb_tensor_resized(
            gt_path, front_cam.image_width, front_cam.image_height
        )
        mv_items.append(
            (f"extra_front_{front_name}.png", front_cam, gt, front_pose, None)
        )
    timing_extra_front = time.perf_counter()
    for order_i, cam_id in enumerate(camera_ids):
        _, split_name, cam = sorted(by_id[cam_id], key=lambda x: x[0])[0]
        is_front = cam_id in front_ids
        external_gt_path = find_ga_scene_external_gt_path(external_gt_root, cam_id)
        if is_front and front_gt_path:
            gt_path = front_gt_path
            target_source = "front_gt"
        elif external_gt_path:
            gt_path = external_gt_path
            target_source = "gt_root"
            external_count += 1
        else:
            gt_path = getattr(cam, "image_path", "")
            target_source = "scene"
        if is_front and front_gt_path and not os.path.exists(front_gt_path):
            raise FileNotFoundError(f"--ga_mv_front_gt_path not found: {front_gt_path}")
        if not gt_path or not os.path.exists(gt_path):
            raise FileNotFoundError(f"GA scene target image not found for camera {cam_id}: {gt_path}")
        gt = load_rgb_tensor_resized(gt_path, cam.image_width, cam.image_height)
        name = f"ga_cam_{cam_id:02d}_t{selected_timestep:05d}_{split_name}_{cam.image_name}.png"
        mv_items.append((name, cam, gt, side_pose, None))
        if len(target_debug) < 8:
            target_debug.append((cam_id, target_source, os.path.basename(gt_path)))
    timing_side_views = time.perf_counter()

    print(
        "[INFO] GA scene MV cameras: "
        f"timestep={selected_timestep}, camera_ids={camera_ids}, "
        f"front_ids={sorted(front_ids)}, extra_front={bool(extra_front_camera_json)}, "
        f"front_pose={bool(front_pose)}, side_pose={bool(side_pose)}, "
        f"front_gt={front_gt_path or 'scene image'}, "
        f"external_gt={external_count}/{len(camera_ids)} root={external_gt_root or 'none'}"
    )
    for cam_id, target_source, target_base in target_debug:
        print(f"[INFO]   ga_cam_{cam_id:02d} target={target_source}:{target_base}")
    print(
        "[TIMING] GA MV build: "
        f"candidates={timing_candidates - timing_start:.3f}s "
        f"pose_setup={timing_poses - timing_candidates:.3f}s "
        f"extra_front={timing_extra_front - timing_poses:.3f}s "
        f"side_views={timing_side_views - timing_extra_front:.3f}s",
        flush=True,
    )
    return mv_items, selected_timestep


__all__ = ["build_ga_scene_multiview_items"]
