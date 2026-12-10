#!/usr/bin/env python3
"""Export the EMS4D interstitial novel-view protocol in GA camera formats.

The exporter is CPU-only. It reads an ID's calibrated 16-camera transforms and
materializes both dataset-style ``transforms*.json`` and GA-style
``cameras*.json`` files. No checkpoint or source dataset file is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


TOP_IDS = [0, 2, 4, 6, 8, 10, 12, 15]
BOTTOM_IDS = [1, 3, 5, 7, 9, 11, 13, 14]
VERTICAL_ROWS = (("upper-third", 1.0 / 3.0), ("lower-third", 2.0 / 3.0))
ZERO_MOTION_FIELDS = (
    "translation",
    "rotation",
    "neck_pose",
    "jaw_pose",
    "eyes_pose",
    "expr",
    "dynamic_offset",
)
AXIS_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rotation_slerp(a: np.ndarray, b: np.ndarray, amount: float) -> np.ndarray:
    rotations = Rotation.from_matrix(np.stack((a, b), axis=0))
    return Slerp([0.0, 1.0], rotations)([float(amount)]).as_matrix()[0]


def pose_lerp(a: np.ndarray, b: np.ndarray, amount: float) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rotation_slerp(a[:3, :3], b[:3, :3], amount)
    out[:3, 3] = (1.0 - amount) * a[:3, 3] + amount * b[:3, 3]
    return out


def scalar_lerp(a: float, b: float, amount: float) -> float:
    return (1.0 - amount) * float(a) + amount * float(b)


def frame_intrinsics(frame: dict) -> dict[str, float]:
    return {
        "cx": float(frame["cx"]),
        "cy": float(frame["cy"]),
        "fl_x": float(frame["fl_x"]),
        "fl_y": float(frame["fl_y"]),
        "w": int(frame["w"]),
        "h": int(frame["h"]),
    }


def intrinsics_lerp(a: dict, b: dict, amount: float) -> dict[str, float]:
    return {
        "cx": scalar_lerp(a["cx"], b["cx"], amount),
        "cy": scalar_lerp(a["cy"], b["cy"], amount),
        "fl_x": scalar_lerp(a["fl_x"], b["fl_x"], amount),
        "fl_y": scalar_lerp(a["fl_y"], b["fl_y"], amount),
        "w": round(scalar_lerp(a["w"], b["w"], amount)),
        "h": round(scalar_lerp(a["h"], b["h"], amount)),
    }


def interpolate_frame_state(a: dict, b: dict, amount: float) -> tuple[np.ndarray, dict]:
    pose = pose_lerp(
        np.asarray(a["transform_matrix"], dtype=np.float64),
        np.asarray(b["transform_matrix"], dtype=np.float64),
        amount,
    )
    intrinsics = intrinsics_lerp(frame_intrinsics(a), frame_intrinsics(b), amount)
    return pose, intrinsics


def interpolate_states(a: tuple[np.ndarray, dict], b: tuple[np.ndarray, dict], amount: float):
    pose = pose_lerp(a[0], b[0], amount)
    intrinsics = intrinsics_lerp(a[1], b[1], amount)
    return pose, intrinsics


def fov_from_focal(focal: float, pixels: int) -> float:
    return 2.0 * math.atan(float(pixels) / (2.0 * float(focal)))


def focal_from_fov(fov: float, pixels: int) -> float:
    return float(pixels) / (2.0 * math.tan(float(fov) / 2.0))


def frame_payload(
    pose: np.ndarray,
    intrinsics: dict,
    timestep: int,
    camera_index: int,
    camera_id: str,
    neutral_flame_relative: str,
) -> dict:
    width, height = int(intrinsics["w"]), int(intrinsics["h"])
    stem = f"{timestep:05d}_{camera_index:02d}"
    return {
        "timestep_index": int(timestep),
        "timestep_index_original": int(timestep),
        "timestep_id": f"frame_{timestep:05d}",
        "camera_index": int(camera_index),
        "camera_id": camera_id,
        "cx": float(intrinsics["cx"]),
        "cy": float(intrinsics["cy"]),
        "fl_x": float(intrinsics["fl_x"]),
        "fl_y": float(intrinsics["fl_y"]),
        "h": height,
        "w": width,
        "camera_angle_x": fov_from_focal(intrinsics["fl_x"], width),
        "camera_angle_y": fov_from_focal(intrinsics["fl_y"], height),
        "transform_matrix": pose.tolist(),
        "file_path": f"images/{stem}.png",
        "fg_mask_path": f"fg_masks/{stem}.png",
        "flame_param_path": neutral_flame_relative,
    }


def transforms_payload(frames: list[dict]) -> dict:
    if not frames:
        raise ValueError("No frames to export")
    first = frames[0]
    return {
        "frames": frames,
        "cx": first["cx"],
        "cy": first["cy"],
        "fl_x": first["fl_x"],
        "fl_y": first["fl_y"],
        "h": first["h"],
        "w": first["w"],
        "camera_angle_x": first["camera_angle_x"],
        "camera_angle_y": first["camera_angle_y"],
        "timestep_indices": sorted({frame["timestep_index"] for frame in frames}),
        "camera_indices": [frame["camera_index"] for frame in frames],
    }


def frame_to_ga_camera(frame: dict, list_index: int) -> dict:
    raw_c2w = np.asarray(frame["transform_matrix"], dtype=np.float64)
    rasterizer_c2w = raw_c2w @ AXIS_FLIP
    return {
        "id": int(list_index),
        "img_name": Path(frame["file_path"]).stem,
        "width": int(frame["w"]),
        "height": int(frame["h"]),
        "position": rasterizer_c2w[:3, 3].tolist(),
        "rotation": rasterizer_c2w[:3, :3].tolist(),
        "fy": float(frame["fl_y"]),
        "fx": float(frame["fl_x"]),
    }


def front_frame(front_json: Path, timestep: int, camera_index: int, neutral_path: str) -> dict:
    data = json.loads(front_json.read_text(encoding="utf-8"))
    world_view = np.asarray(data["world_view_transform"], dtype=np.float64)
    rasterizer_c2w = np.linalg.inv(world_view.T)
    raw_c2w = rasterizer_c2w @ AXIS_FLIP
    width = int(data.get("width", data.get("image_width")))
    height = int(data.get("height", data.get("image_height")))
    intrinsics = {
        "cx": 0.5 * width,
        "cy": 0.5 * height,
        "fl_x": focal_from_fov(float(data["fovx"]), width),
        "fl_y": focal_from_fov(float(data["fovy"]), height),
        "w": width,
        "h": height,
    }
    return frame_payload(
        raw_c2w,
        intrinsics,
        timestep,
        camera_index,
        "synthetic_front",
        neutral_path,
    )


def select_existing_frames(payload: dict, timestep: int) -> dict[int, dict]:
    selected = {}
    for frame in payload.get("frames", []):
        if int(frame.get("timestep_index", -1)) != timestep:
            continue
        camera_index = int(frame.get("camera_index", -1))
        if 0 <= camera_index <= 15 and camera_index not in selected:
            selected[camera_index] = frame
    missing = sorted(set(range(16)) - set(selected))
    if missing:
        raise RuntimeError(f"Missing camera ids at timestep {timestep}: {missing}")
    return selected


def create_neutral_flame(source_transforms: Path, source_frame: dict, output_path: Path) -> dict:
    source_path = Path(source_frame["flame_param_path"])
    if not source_path.is_absolute():
        source_path = source_transforms.parent / source_path
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    source = np.load(source_path, allow_pickle=False)
    arrays = {key: np.asarray(source[key]).copy() for key in source.files}
    zeroed = {}
    for key in ZERO_MOTION_FIELDS:
        if key not in arrays:
            continue
        arrays[key] = np.zeros_like(arrays[key])
        zeroed[key] = float(np.max(np.abs(arrays[key]))) if arrays[key].size else 0.0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **arrays)
    return {
        "source": str(source_path.resolve()),
        "source_sha256": sha256(source_path),
        "output": str(output_path.resolve()),
        "output_sha256": sha256(output_path),
        "zeroed_fields": list(zeroed),
        "verified_max_abs_after_zero": zeroed,
        "preserved_fields": sorted(set(arrays) - set(zeroed)),
    }


def build_novel_frames(
    existing: dict[int, dict],
    timestep: int,
    camera_index_start: int,
    neutral_path: str,
) -> tuple[list[dict], list[dict]]:
    frames = []
    records = []
    novel_index = 0
    for row_name, vertical_fraction in VERTICAL_ROWS:
        for cell in range(7):
            top_state = interpolate_frame_state(
                existing[TOP_IDS[cell]], existing[TOP_IDS[cell + 1]], 0.5
            )
            bottom_state = interpolate_frame_state(
                existing[BOTTOM_IDS[cell]], existing[BOTTOM_IDS[cell + 1]], 0.5
            )
            pose, intrinsics = interpolate_states(top_state, bottom_state, vertical_fraction)
            camera_index = camera_index_start + novel_index
            frame = frame_payload(
                pose,
                intrinsics,
                timestep,
                camera_index,
                f"ems4d_novel_{row_name}_cell_{cell:02d}",
                neutral_path,
            )
            frames.append(frame)
            records.append(
                {
                    "novel_index": novel_index,
                    "camera_index": camera_index,
                    "row": row_name,
                    "cell": cell,
                    "vertical_fraction": vertical_fraction,
                    "top_parents": [TOP_IDS[cell], TOP_IDS[cell + 1]],
                    "bottom_parents": [BOTTOM_IDS[cell], BOTTOM_IDS[cell + 1]],
                    "file_path": frame["file_path"],
                }
            )
            novel_index += 1
    return frames, records


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-transforms", type=Path, required=True)
    parser.add_argument("--front-camera-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subject-id", required=True)
    parser.add_argument("--timestep", type=int, default=0)
    parser.add_argument("--camera-index-start", type=int, default=16)
    parser.add_argument("--synthetic-camera-index", type=int, default=30)
    return parser.parse_args()


def export(args: argparse.Namespace, output_dir: Path, destination: Path) -> None:
    source_transforms = args.source_transforms.resolve()
    front_json = args.front_camera_json.resolve()

    source_payload = json.loads(source_transforms.read_text(encoding="utf-8"))
    existing = select_existing_frames(source_payload, args.timestep)
    neutral_relative = "flame_param/neutral_zero.npz"
    neutral = create_neutral_flame(
        source_transforms,
        existing[0],
        output_dir / neutral_relative,
    )
    neutral["output"] = str(destination / neutral_relative)
    with np.load(output_dir / neutral_relative, allow_pickle=False) as flame:
        motion = {name: flame[name] for name in ZERO_MOTION_FIELDS if name != "dynamic_offset"}
    np.savez_compressed(output_dir / "neutral_motion_override.npz", **motion)
    novel_frames, novel_records = build_novel_frames(
        existing,
        args.timestep,
        args.camera_index_start,
        neutral_relative,
    )
    synthetic = front_frame(
        front_json,
        args.timestep,
        args.synthetic_camera_index,
        neutral_relative,
    )

    existing_neutral = []
    for camera_index in range(16):
        source_frame = existing[camera_index]
        frame = dict(source_frame)
        frame["flame_param_path"] = neutral_relative
        existing_neutral.append(frame)
    eval31_frames = existing_neutral + [synthetic] + novel_frames

    transforms_novel = transforms_payload(novel_frames)
    transforms_eval31 = transforms_payload(eval31_frames)
    cameras_novel = [frame_to_ga_camera(frame, idx) for idx, frame in enumerate(novel_frames)]
    cameras_eval31 = [frame_to_ga_camera(frame, idx) for idx, frame in enumerate(eval31_frames)]

    outputs = {
        "transforms_novel14": output_dir / "transforms_novel14.json",
        "cameras_novel14": output_dir / "cameras_novel14.json",
        "transforms_eval31": output_dir / "transforms_eval31.json",
        "cameras_eval31": output_dir / "cameras_eval31.json",
    }
    write_json(outputs["transforms_novel14"], transforms_novel)
    write_json(outputs["cameras_novel14"], cameras_novel)
    write_json(outputs["transforms_eval31"], transforms_eval31)
    write_json(outputs["cameras_eval31"], cameras_eval31)

    manifest = {
        "protocol": "ems4d_interstitial_novel_view_v1",
        "subject_id": args.subject_id,
        "timestep": args.timestep,
        "source_transforms": str(source_transforms),
        "source_transforms_sha256": sha256(source_transforms),
        "front_camera_json": str(front_json),
        "front_camera_json_sha256": sha256(front_json),
        "coordinate_contract": {
            "transforms_files": "original dataset c2w; GA loader applies diag(1,-1,-1,1)",
            "cameras_files": "post-axis-flip rasterizer c2w position/rotation",
        },
        "neutral_contract": neutral,
        "ordering": {
            "novel14": "upper-third cells 0..6, then lower-third cells 0..6",
            "eval31": "existing cameras 0..15, synthetic front, novel14",
        },
        "generation": {
            "top_row_ids": TOP_IDS,
            "bottom_row_ids": BOTTOM_IDS,
            "horizontal_fraction": 0.5,
            "vertical_rows": [
                {"name": name, "fraction_from_top_to_bottom": fraction}
                for name, fraction in VERTICAL_ROWS
            ],
            "translation": "linear interpolation",
            "rotation": "SO(3) SLERP",
            "intrinsics": "linear interpolation",
        },
        "novel_views": novel_records,
        "outputs": {
            name: {"path": str(destination / path.name), "sha256": sha256(path)}
            for name, path in outputs.items()
        },
    }
    manifest_path = output_dir / "camera_set_manifest.json"
    write_json(manifest_path, manifest)

    readme = f"""# EMS4D interstitial novel camera set v1 — ID {args.subject_id}

Generated from the ID-specific calibrated 16-camera rig.  For a different ID,
run the exporter again with that ID's `transforms.json` and synthetic-front JSON;
do not reuse ID {args.subject_id}'s absolute poses unless the calibration is known identical.

Files:
- `transforms_novel14.json`: dataset-compatible novel-only camera list.
- `cameras_novel14.json`: GA `cameras.json`-compatible novel-only list.
- `transforms_eval31.json`: existing 16 + synthetic front + novel 14.
- `cameras_eval31.json`: the same 31 cameras in GA output format.
- `flame_param/neutral_zero.npz`: identity shape/static preserved; all motion/expression zero.
- `camera_set_manifest.json`: protocol, ordering, hashes, and provenance.

Novel ordering is upper-third cells 0..6 followed by lower-third cells 0..6.
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    args = parse_args()
    destination = args.output_dir.absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"choose a new output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "camera-set"
        export(args, stage, destination)
        stage.rename(destination)
    print(destination / "camera_set_manifest.json")


if __name__ == "__main__":
    main()
