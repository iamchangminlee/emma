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
    if target.resolve().parent == examples:
        return True
    return any(
        target.stat().st_size == portrait.stat().st_size and sha256_file(target) == sha256_file(portrait)
        for portrait in (examples / "clown.png", examples / "mr-incredible.png")
        if portrait.is_file()
    )


def _validate_motion_file(path: Path, digest) -> None:
    if not path.is_file() or path.is_symlink():
        raise AnimationError(f"missing or unsafe motion: {path}")
    with np.load(path, allow_pickle=False) as values:
        for field in EXACT_MOTION_FIELDS:
            if field not in values:
                raise AnimationError(f"motion omits {field}: {path}")
            value = np.asarray(values[field])
            if not np.isfinite(value).all():
                raise AnimationError(f"motion contains non-finite {field}: {path}")
            if digest is not None:
                digest.update(value.size.to_bytes(4, "little"))
                digest.update(value.astype("<f4", copy=False).tobytes())


def validate_animation(scene: Path, *, require_exp2_306: bool = False) -> tuple[Path, int]:
    motion_dir = scene / "flame_param"
    files = sorted(motion_dir.glob("*.npz"))
    if not files:
        raise AnimationError(f"animation has no motion files: {motion_dir}")
    expected = [f"{index:05d}.npz" for index in range(len(files))]
    if [path.name for path in files] != expected:
        raise AnimationError(f"animation motion is not contiguous: {motion_dir}")
    digest = hashlib.sha256() if require_exp2_306 else None
    for path in files:
        _validate_motion_file(path, digest)
    if digest is not None and (len(files) != EXP2_FRAMES_306 or digest.hexdigest() != EXP2_306_SHA256):
        raise AnimationError("expected the 116 original frames of subject 306 EXP-2. See docs/input-avatar.md")
    transforms = _load_json(scene / "transforms.json")
    timesteps = sorted({int(frame["timestep_index"]) for frame in transforms["frames"]})
    if timesteps != list(range(len(files))):
        raise AnimationError("animation transforms and motion timesteps disagree")
    return motion_dir, len(files)
