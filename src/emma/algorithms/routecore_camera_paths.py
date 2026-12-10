"""Qualified camera and target path resolution for RouteCore."""

from __future__ import annotations

import glob
import os
import re


def find_ga_scene_external_gt_path(gt_root_dir, cam_id):
    root = str(gt_root_dir or "")
    if not root or not os.path.isdir(root):
        return ""
    candidates = [
        f"00000_{int(cam_id):02d}.png",
        f"00000_{int(cam_id):02d}.jpg",
        f"cam_{int(cam_id):02d}.png",
        f"cam_{int(cam_id):02d}.jpg",
        f"ga_cam_{int(cam_id):02d}.png",
        f"ga_cam_{int(cam_id):02d}.jpg",
        f"{int(cam_id):02d}.png",
        f"{int(cam_id):02d}.jpg",
        f"{int(cam_id)}.png",
        f"{int(cam_id)}.jpg",
    ]
    for name in candidates:
        path = os.path.join(root, name)
        if os.path.exists(path):
            return path
    matches = sorted(glob.glob(os.path.join(root, f"*_{int(cam_id):02d}.png")))
    if not matches:
        matches = sorted(glob.glob(os.path.join(root, f"*_{int(cam_id):02d}.jpg")))
    return matches[0] if matches else ""


def canonical_mvc_cam_id_from_item_name(item_name, fallback=None):
    text = str(item_name or "")
    m = re.search(r"ga_cam_(\d+)", text)
    if m:
        return int(m.group(1))
    m = re.search(r"00000_(\d+)", text)
    if m:
        return int(m.group(1))
    return fallback


def canonical_mvc_format_cam_path(root, pattern, cam_id, item_name=""):
    root = str(root or "")
    pattern = str(pattern or "")
    if not root or not pattern or cam_id is None:
        return ""
    stem = os.path.splitext(os.path.basename(str(item_name or "")))[0]
    try:
        name = pattern.format(cam=int(cam_id), cam02=int(cam_id), name=stem)
    except Exception:
        name = pattern
    return os.path.join(root, name)


__all__ = [
    "find_ga_scene_external_gt_path",
    "canonical_mvc_cam_id_from_item_name",
    "canonical_mvc_format_cam_path",
]
