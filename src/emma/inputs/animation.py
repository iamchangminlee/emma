"""Validate FLAME motion for avatar export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from emma.paths import EMMS_SOURCE_ROOT
from emma.runtime.integrity import sha256_file


# The tracked scene and the GaussianAvatars motion archive store the same
# values in different NPZ layouts. Hash the six motion fields in timestep order.
EXP2_FRAMES_306 = 116
EXP2_306_SHA256 = "deadb23f254c796b2ac100218b0c72f8a0a65be185ccf1454936800f56a23156"
EXACT_MOTION_FIELDS = (
    "translation",
    "rotation",
    "neck_pose",
    "jaw_pose",
    "eyes_pose",
    "expr",
)


class AnimationError(RuntimeError):
    """Raised when motion is missing, invalid, or from the wrong sequence."""


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise AnimationError(f"missing or unsafe JSON: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise AnimationError(f"invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise AnimationError(f"JSON root is not an object: {path}")
    return value


def is_demo_portrait(target: Path) -> bool:
    """Recognize either bundled portrait after it has been copied into a run."""
    examples = EMMS_SOURCE_ROOT / "examples/306"
    return any(
        target.stat().st_size == portrait.stat().st_size and sha256_file(target) == sha256_file(portrait)
        for portrait in (examples / "clown.png", examples / "mr-incredible.png")
        if portrait.is_file()
    )


def read_motion_frame(path: Path, expression_size: int) -> dict[str, np.ndarray]:
    """Use the same FLAME vectors for preflight, EXP-2 identification and export."""
    if not path.is_file() or path.is_symlink():
        raise AnimationError(f"missing or unsafe motion: {path}")
    frame = {}
    with np.load(path, allow_pickle=False) as values:
        for field in EXACT_MOTION_FIELDS:
            if field not in values:
                raise AnimationError(f"motion omits {field}: {path}")
            value = values[field]
            size = {"expr": expression_size, "eyes_pose": 6}.get(field, 3)
            if value.shape not in ((size,), (1, size)):
                raise AnimationError(f"{path}: {field} has shape {value.shape}, expected ({size},) or (1, {size})")
            if value.dtype.kind not in "fiu" or not np.isfinite(value).all():
                raise AnimationError(f"invalid or non-finite {field}: {path}")
            frame[field] = value.reshape(size)
    return frame


def validate_animation(scene: Path, source_scene: Path, *, require_exp2_306: bool = False) -> dict[str, np.ndarray]:
    source = source_scene / "flame_param/00000.npz"
    with np.load(source, allow_pickle=False) as avatar:
        expr = avatar.get("expr")
        if expr is None or expr.ndim != 2 or expr.shape[0] != 1 or not expr.size:
            raise AnimationError(f"expected a GA expression with shape (1, D) in {source}")
        expression_size = expr.shape[1]
    motion = load_motion(scene / "flame_param", expression_size, require_exp2_306=require_exp2_306)
    transforms = _load_json(scene / "transforms.json")
    try:
        timesteps = sorted({int(frame["timestep_index"]) for frame in transforms["frames"]})
    except (KeyError, TypeError, ValueError) as error:
        raise AnimationError(f"invalid animation timesteps in {scene / 'transforms.json'}") from error
    if timesteps != list(range(len(motion["expr"]))):
        raise AnimationError("animation transforms and motion timesteps disagree")
    return motion


def load_motion(motion_dir: Path, expression_size: int, *, require_exp2_306: bool = False) -> dict[str, np.ndarray]:
    """Keep the exact frames verified here for export, in timestep order."""
    files = sorted(motion_dir.glob("*.npz"))
    if not files:
        raise AnimationError(f"animation has no motion files: {motion_dir}")
    expected = [f"{index:05d}.npz" for index in range(len(files))]
    if [path.name for path in files] != expected:
        raise AnimationError(f"animation motion is not contiguous: {motion_dir}")
    digest = hashlib.sha256() if require_exp2_306 else None
    frames = []
    for path in files:
        frame = read_motion_frame(path, expression_size)
        frames.append(frame)
        if digest is not None:
            for value in frame.values():
                digest.update(value.size.to_bytes(4, "little"))
                digest.update(value.astype("<f4", copy=False).tobytes())
    if digest is not None and (len(files) != EXP2_FRAMES_306 or digest.hexdigest() != EXP2_306_SHA256):
        raise AnimationError("expected the 116 original frames of subject 306 EXP-2. See docs/input-avatar.md")
    return {key: np.stack([frame[key] for frame in frames]) for key in EXACT_MOTION_FIELDS}
