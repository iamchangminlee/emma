"""Select and load cameras for neutral and per-view supervision."""

from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path
from typing import Any

import torch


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


def parse_ga_scene_camera_id(cam):
    name = str(getattr(cam, "image_name", "") or "")
    try:
        return int(name.rsplit("_", 1)[-1])
    except Exception:
        return None


def parse_ga_scene_timestep(cam):
    timestep = getattr(cam, "timestep", None)
    if timestep is not None:
        return int(timestep)
    name = str(getattr(cam, "image_name", "") or "")
    try:
        return int(name.split("_", 1)[0])
    except Exception:
        return None


def iter_ga_scene_cameras_all_splits(scene):
    out = []
    for split_name, table_name in (
        ("train", "train_cameras"),
        ("val", "val_cameras"),
        ("test", "test_cameras"),
    ):
        table = getattr(scene, table_name, {}) or {}
        for cam in table.get(1.0, []):
            out.append((split_name, cam))
    return out


def pick_reference_scene_camera(scene, timestep=0):
    camera_dataset = scene.getTrainCameras()
    cameras = getattr(camera_dataset, "cameras", camera_dataset)
    if not cameras:
        raise RuntimeError("scene.getTrainCameras() is empty")
    same_ts = [
        camera
        for camera in cameras
        if getattr(camera, "timestep", None) == timestep
    ]
    return same_ts[0] if same_ts else cameras[0]


# Bound to detached ``scene.cameras.MiniCam`` only after the detached optimizer
# has completed its historical imports. Keeping the dependency explicit avoids
# importing the detached Scene package from the clean EMMS module itself.
MiniCam: Any = None


def build_minicam_from_saved_json(path, reference_cam):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    device = reference_cam.world_view_transform.device
    dtype = reference_cam.world_view_transform.dtype
    cam = MiniCam(
        width=int(data.get("width", data.get("image_width"))),
        height=int(data.get("height", data.get("image_height"))),
        fovy=float(data["fovy"]),
        fovx=float(data["fovx"]),
        znear=float(data.get("znear", getattr(reference_cam, "znear", 0.01))),
        zfar=float(data.get("zfar", getattr(reference_cam, "zfar", 100.0))),
        world_view_transform=torch.tensor(
            data["world_view_transform"], device=device, dtype=dtype
        ),
        full_proj_transform=torch.tensor(
            data["full_proj_transform"], device=device, dtype=dtype
        ),
        timestep=data.get("timestep", None),
    )
    return cam, str(data.get("image_path", "")), str(data.get("name", "saved_front"))


@torch.no_grad()
def get_target_center(gaussians):
    if hasattr(gaussians, "verts") and gaussians.verts is not None:
        v = gaussians.verts[0] if gaussians.verts.dim() == 3 else gaussians.verts
        return v.mean(dim=0).detach()
    return gaussians.get_xyz.mean(dim=0).detach()


def canonical_mvc_vhap_fit_key(text):
    base = os.path.basename(str(text or ""))
    stem = os.path.splitext(base)[0]
    m = re.match(r"^mv_\d{4}_(.+)$", stem)
    if m:
        stem = os.path.splitext(m.group(1))[0]
    m = re.search(r"(\d{5}_\d{2})", stem)
    if m:
        return m.group(1)
    m = re.search(r"front_(\d+)", stem)
    if m:
        return f"front_{m.group(1)}"
    return stem


def canonical_mvc_find_vhap_fit_mesh(run_dir):
    mesh_dir = os.path.join(run_dir, "train", "mesh")
    preferred = [
        os.path.join(mesh_dir, "frame_00000_2499_rgb_init_offset_refined_v1.obj"),
        os.path.join(mesh_dir, "frame_00000_2499_rgb_init_offset.obj"),
    ]
    for path in preferred:
        if os.path.exists(path):
            return path
    candidates = sorted(glob.glob(os.path.join(mesh_dir, "frame_00000_*rgb_init_offset*.obj")))
    if not candidates:
        candidates = sorted(glob.glob(os.path.join(mesh_dir, "*.obj")))
    if not candidates:
        return ""
    refined = [p for p in candidates if "refined" in os.path.basename(p)]
    return refined[-1] if refined else candidates[-1]


def canonical_mvc_collect_per_view_vhap_fits(root):
    root = str(root or "")
    if not root or not os.path.isdir(root):
        return {}
    mapping = {}
    for seq_dir in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(seq_dir):
            continue
        key = canonical_mvc_vhap_fit_key(os.path.basename(seq_dir))
        run_dirs = [d for d in sorted(glob.glob(os.path.join(seq_dir, "*")), reverse=True) if os.path.isdir(d)]
        for run_dir in run_dirs:
            npz_path = os.path.join(run_dir, "tracked_flame_params_30.npz")
            obj_path = canonical_mvc_find_vhap_fit_mesh(run_dir)
            if os.path.exists(npz_path) and obj_path and os.path.exists(obj_path):
                mapping[key] = {
                    "npz": npz_path,
                    "obj": obj_path,
                    "run": run_dir,
                }
                break
    return mapping


def canonical_mvc_lookup_per_view_vhap_fit(mapping, name):
    if not mapping:
        return None
    key = canonical_mvc_vhap_fit_key(name)
    if key in mapping:
        return mapping[key]
    base = os.path.basename(str(name or ""))
    stem = os.path.splitext(base)[0]
    for candidate in (base, stem):
        if candidate in mapping:
            return mapping[candidate]
    return None
