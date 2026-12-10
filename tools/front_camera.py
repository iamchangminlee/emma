"""Save EMMA's front camera from a calibrated GaussianAvatars transforms frame."""

import argparse
import json
from pathlib import Path

import numpy as np


def front_camera(scene, camera_index, timestep):
    paths = [scene / "transforms.json"]
    if not paths[0].is_file():
        paths = [scene / f"transforms_{split}.json" for split in ("train", "val", "test")]
        paths = [p for p in paths if p.is_file()]
    frames = []
    for path in paths:
        doc = json.loads(path.read_text())
        defaults = {k: v for k, v in doc.items() if k != "frames"}
        frames.extend({**defaults, **f} for f in doc["frames"] if f["timestep_index"] == timestep)
    if camera_index is None:
        # In GA's NeRF convention the camera's local +Z axis points back toward the rig.
        def frontal_score(frame):
            transform = np.asarray(frame["transform_matrix"], dtype=float)
            if transform.shape != (4, 4) or not np.isfinite(transform).all():
                raise ValueError("invalid camera pose")
            axis = transform[:3, 2]
            return float(axis[2]) / max(float(np.linalg.norm(axis)), 1e-12)

        best = max(frames, key=frontal_score, default=None)
        if best is None or frontal_score(best) <= 0:
            raise ValueError("no front-facing camera at this timestep. Supply --camera-index or front_camera.json")
        camera_index = best["camera_index"]
    matches = [f for f in frames if f["camera_index"] == camera_index]
    if len(matches) != 1:
        raise ValueError(f"expected one frame for camera {camera_index}, timestep {timestep}; found {len(matches)}")
    f = matches[0]
    width, height, fx, fy = (f[k] for k in ("w", "h", "fl_x", "fl_y"))
    if min(width, height, fx, fy) <= 0 or not np.isfinite([width, height, fx, fy]).all():
        raise ValueError("invalid camera dimensions or focal lengths")
    # GA converts NeRF's OpenGL camera axes to COLMAP, then stores row-vector matrices.
    c2w = np.asarray(f["transform_matrix"], dtype=float) @ np.diag([1., -1., -1., 1.])
    if c2w.shape != (4, 4) or not np.isfinite(c2w).all():
        raise ValueError("invalid 4x4 camera pose")
    try:
        view = np.linalg.inv(c2w).T
    except np.linalg.LinAlgError as error:
        raise ValueError("camera pose is singular") from error
    near, far = 0.01, 100.0
    projection = np.zeros((4, 4))
    projection[0, 0], projection[1, 1] = 2 * fx / width, 2 * fy / height
    projection[2, 2], projection[2, 3], projection[3, 2] = far / (far - near), 1, -near * far / (far - near)
    return dict(name=f"camera_{camera_index}", width=width, height=height,
                fovx=float(2 * np.arctan(width / (2*fx))), fovy=float(2 * np.arctan(height / (2*fy))),
                znear=near, zfar=far, timestep=timestep, world_view_transform=view.tolist(),
                full_proj_transform=(view @ projection).tolist(), camera_center=c2w[:3, 3].tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True, type=Path)
    p.add_argument("--camera-index", required=True, type=int)
    p.add_argument("--timestep", default=0, type=int)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = front_camera(args.scene, args.camera_index, args.timestep)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
