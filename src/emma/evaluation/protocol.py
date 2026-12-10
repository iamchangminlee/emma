"""Typed, fail-closed access to the frozen EMMS paper evaluation protocol."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from emma.optimization.context import OptimizationContext, load_optimization_context
from emma.optimization.paper_recipe import (
    ExecutionRecipeError,
    FULL_RECIPE_ID,
    resolve_execution_recipe,
)
from emma.optimization.process import sha256
from emma.paths import EMMS_SOURCE_ROOT


PROTOCOL_PATH = (
    EMMS_SOURCE_ROOT / "configs" / "protocols" / "emms_paper_evaluation_v1.json"
)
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


class EvaluationProtocolError(RuntimeError):
    """Raised when a frozen evaluation input violates the paper protocol."""


@dataclass(frozen=True)
class CameraRecord:
    name: str
    novel_index: int
    row: str
    cell: int
    camera_index: int
    frame: dict[str, Any]


@dataclass(frozen=True)
class EvaluationCase:
    optimization: OptimizationContext
    protocol_path: Path
    protocol_sha256: str
    protocol: dict[str, Any]
    camera_root: Path
    camera_manifest: Path
    camera_transforms: Path
    neutral_motion: Path
    animation_sequence: str
    animation_scene: Path
    animation_motion_dir: Path
    animation_frame_count: int
    neutral_cameras: tuple[CameraRecord, ...]
    animation_cameras: tuple[CameraRecord, ...]

    @property
    def output_root(self) -> Path:
        return self.optimization.plan.evaluation_root / "renders"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise EvaluationProtocolError(f"missing or unsafe JSON: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise EvaluationProtocolError(f"invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise EvaluationProtocolError(f"JSON root is not an object: {path}")
    return value


def _records(context: OptimizationContext) -> dict[str, Path]:
    return {
        str(record["logical_path"]): Path(str(record["path"]))
        for record in context.plan.records
    }


def is_demo_portrait(target: Path) -> bool:
    """Recognize either bundled portrait after it has been copied into a run."""
    examples = EMMS_SOURCE_ROOT / "examples/306"
    if target.resolve().parent == examples:
        return True
    return any(
        target.stat().st_size == portrait.stat().st_size and sha256(target) == sha256(portrait)
        for portrait in (examples / "clown.png", examples / "mr-incredible.png")
        if portrait.is_file()
    )


def _validate_motion_file(path: Path, *, require_zero: bool, digest=None) -> None:
    if not path.is_file() or path.is_symlink():
        raise EvaluationProtocolError(f"missing or unsafe motion: {path}")
    with np.load(path, allow_pickle=False) as values:
        for field in EXACT_MOTION_FIELDS:
            if field not in values:
                raise EvaluationProtocolError(f"motion omits {field}: {path}")
            value = np.asarray(values[field])
            if not np.isfinite(value).all():
                raise EvaluationProtocolError(f"motion contains non-finite {field}: {path}")
            if digest is not None:
                digest.update(value.size.to_bytes(4, "little"))
                digest.update(value.astype("<f4", copy=False).tobytes())
            if require_zero and np.any(value != 0):
                raise EvaluationProtocolError(f"neutral motion is not exactly zero: {path}:{field}")


def _camera_records(
    protocol: dict[str, Any], manifest: dict[str, Any], transforms: dict[str, Any]
) -> tuple[tuple[CameraRecord, ...], tuple[CameraRecord, ...]]:
    novel = manifest.get("novel_views")
    frames = transforms.get("frames")
    if not isinstance(novel, list) or len(novel) != 14:
        raise EvaluationProtocolError("camera manifest must contain exactly 14 novel views")
    if not isinstance(frames, list) or len(frames) != 14:
        raise EvaluationProtocolError("camera transforms must contain exactly 14 frames")
    neutral: list[CameraRecord] = []
    for index, (metadata, frame) in enumerate(zip(novel, frames, strict=True)):
        if int(metadata.get("novel_index", -1)) != index:
            raise EvaluationProtocolError(f"non-contiguous novel camera index: {index}")
        if int(metadata["camera_index"]) != int(frame["camera_index"]):
            raise EvaluationProtocolError(f"camera metadata/frame mismatch at {index}")
        row = str(metadata["row"])
        neutral.append(
            CameraRecord(
                name=f"n{index:02d}_{row}",
                novel_index=index,
                row=row,
                cell=int(metadata["cell"]),
                camera_index=int(metadata["camera_index"]),
                frame=frame,
            )
        )
    animation: list[CameraRecord] = []
    for expected in protocol["camera_contract"]["animation"]["views"]:
        index = int(expected["novel_index"])
        camera = neutral[index]
        if (
            camera.name != str(expected["name"])
            or camera.cell != int(expected["cell"])
            or camera.camera_index != int(expected["camera_index"])
        ):
            raise EvaluationProtocolError(f"animation camera contract mismatch: {expected}")
        animation.append(camera)
    if len(animation) != 3:
        raise EvaluationProtocolError("animation evaluation must use exactly three cameras")
    return tuple(neutral), tuple(animation)


def validate_animation(scene: Path, *, require_exp2_306: bool = False) -> tuple[Path, int]:
    motion_dir = scene / "flame_param"
    files = sorted(motion_dir.glob("*.npz"))
    if not files:
        raise EvaluationProtocolError(f"animation has no motion files: {motion_dir}")
    expected = [f"{index:05d}.npz" for index in range(len(files))]
    if [path.name for path in files] != expected:
        raise EvaluationProtocolError(f"animation motion is not contiguous: {motion_dir}")
    digest = hashlib.sha256() if require_exp2_306 else None
    for path in files:
        _validate_motion_file(path, require_zero=False, digest=digest)
    if digest is not None and (len(files) != EXP2_FRAMES_306 or digest.hexdigest() != EXP2_306_SHA256):
        raise EvaluationProtocolError("expected the 116 original frames of subject 306 EXP-2. See docs/input-avatar.md")
    transforms = _load_json(scene / "transforms.json")
    timesteps = sorted({int(frame["timestep_index"]) for frame in transforms["frames"]})
    if timesteps != list(range(len(files))):
        raise EvaluationProtocolError("animation transforms and motion timesteps disagree")
    return motion_dir, len(files)


def load_evaluation_case(
    *, case_key: str, run_id: str, recipe_id: str = FULL_RECIPE_ID
) -> EvaluationCase:
    if case_key.startswith("custom/"):
        raise EvaluationProtocolError("the paper evaluation protocol requires a benchmark subject and its held-out sequence")
    try:
        optimization = load_optimization_context(
            case_key=case_key,
            run_id=run_id,
            recipe=resolve_execution_recipe(recipe_id),
        )
    except ExecutionRecipeError as error:
        raise EvaluationProtocolError(str(error)) from error
    if not optimization.paths.final_manifest.is_file():
        raise EvaluationProtocolError(
            f"native optimization is not complete: {optimization.paths.final_manifest}"
        )
    protocol = _load_json(PROTOCOL_PATH)
    if protocol.get("status") != "frozen":
        raise EvaluationProtocolError("paper evaluation protocol is not frozen")
    identity = optimization.plan.case.identity
    sequence = str(protocol["animation_contract"]["identities"][identity])
    records = _records(optimization)
    camera_root = records[f"cameras/evaluation/{identity}"]
    camera_manifest = camera_root / "camera_set_manifest.json"
    camera_transforms = camera_root / "transforms_novel14.json"
    manifest = _load_json(camera_manifest)
    transforms = _load_json(camera_transforms)
    if manifest.get("protocol") != protocol["camera_contract"]["camera_set_protocol"]:
        raise EvaluationProtocolError("camera-set protocol identity mismatch")
    if str(manifest.get("subject_id")) != identity:
        raise EvaluationProtocolError("camera-set identity mismatch")
    neutral, animation = _camera_records(protocol, manifest, transforms)
    neutral_motion = records[f"motions/neutral/{identity}.npz"]
    _validate_motion_file(neutral_motion, require_zero=True)
    animation_scene = records[f"motions/animation/{identity}_{sequence}"]
    animation_motion_dir, frame_count = validate_animation(animation_scene, require_exp2_306=identity == "306")
    return EvaluationCase(
        optimization=optimization,
        protocol_path=PROTOCOL_PATH,
        protocol_sha256=sha256(PROTOCOL_PATH),
        protocol=protocol,
        camera_root=camera_root,
        camera_manifest=camera_manifest,
        camera_transforms=camera_transforms,
        neutral_motion=neutral_motion,
        animation_sequence=sequence,
        animation_scene=animation_scene,
        animation_motion_dir=animation_motion_dir,
        animation_frame_count=frame_count,
        neutral_cameras=neutral,
        animation_cameras=animation,
    )


__all__ = [
    "CameraRecord",
    "EXACT_MOTION_FIELDS",
    "EvaluationCase",
    "EvaluationProtocolError",
    "PROTOCOL_PATH",
    "load_evaluation_case",
    "validate_animation",
]
