"""Prepare the two calibrated poses directly from the tracked FLAME scene."""

import json
import math
from pathlib import Path

import numpy as np

from emma.inputs.animation import read_motion_frame


def source_frame(scene: Path, timestep: int) -> Path:
    # GaussianAvatars takes the first mesh per split, with test overriding train.
    for split in ("test", "train"):
        frames = json.loads((scene / f"transforms_{split}.json").read_text())["frames"]
        for frame in frames:
            if frame.get("timestep_index") == timestep:
                relative = Path(frame["flame_param_path"])
                path = scene / relative
                if relative.is_absolute() or ".." in relative.parts or not path.resolve().is_relative_to(scene):
                    raise ValueError(f"FLAME frame outside the tracked scene: {path}")
                return path
    raise ValueError(f"No FLAME mesh for frame {timestep} in {scene}")


def write_camera_motion(context) -> None:
    """Keep the capture pose for side cameras and zero the pose for the front."""
    paths = context.paths
    frame = source_frame(context.inputs.source_scene, context.recipe.ga_timestep)
    with np.load(frame, allow_pickle=False) as data:
        shape = data["shape"].astype(np.float32)
        offset = data["static_offset"].astype(np.float32)
        expression_size = data["expr"].shape[-1]
    if shape.shape not in ((300,), (1, 300)) or not np.isfinite(shape).all():
        raise ValueError(f"Invalid FLAME shape in {frame}")
    if offset.ndim == 2:
        offset = offset[None]
    if offset.shape not in ((1, 5023, 3), (1, 5143, 3)) or not np.isfinite(offset).all():
        raise ValueError(f"Invalid FLAME static offsets in {frame}")
    # The FLAME 2023 template gains 120 vertices when GaussianAvatars adds teeth.
    if offset.shape[1] == 5023:
        offset = np.pad(offset, ((0, 0), (0, 120), (0, 0)))

    motion = read_motion_frame(frame, expression_size)
    side = {key: value.astype(np.float32)[None] for key, value in motion.items()}
    for key in ("jaw_pose", "eyes_pose", "expr"):
        side[key].fill(0)
    lights = np.zeros((9, 3), np.float32)
    lights[0] = math.sqrt(4.0 * math.pi)
    side.update(shape=shape.reshape(-1), static_offset=offset, lights=lights,
                focal_length=np.array([1.5], np.float32))
    front = dict(side)
    for key in ("translation", "rotation", "neck_pose"):
        front[key] = np.zeros_like(side[key])
    paths.source_init.mkdir(parents=True, exist_ok=True)
    for path, pose in ((paths.source_neutral_motion, front), (paths.source_side_motion, side)):
        with path.open("xb") as stream:
            np.savez(stream, **pose)
