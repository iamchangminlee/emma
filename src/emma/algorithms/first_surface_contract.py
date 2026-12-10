"""Frozen command and file contract for first-surface refinement."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch


class FirstSurfaceError(RuntimeError):
    """Raised when the frozen first-surface contract cannot be satisfied."""


GAUSSIAN_ATTRIBUTES = (
    "_xyz",
    "_features_dc",
    "_features_rest",
    "_scaling",
    "_rotation",
    "_opacity",
)
FIXED_GLOBAL_ATTRIBUTES = (
    "_xyz",
    "_features_rest",
    "_scaling",
    "_rotation",
)


def checkpoint_iteration(path: str | Path) -> int:
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, (tuple, list)) or len(checkpoint) != 2:
        raise FirstSurfaceError(f"unsupported checkpoint container: {path}")
    try:
        iteration = int(checkpoint[1])
    except (TypeError, ValueError) as error:
        raise FirstSurfaceError(
            f"checkpoint iteration is not an integer: {path}"
        ) from error
    if iteration < 0:
        raise FirstSurfaceError(f"checkpoint iteration is negative: {iteration}")
    return iteration


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_provenance(path: str | Path) -> dict[str, str]:
    if not path:
        return {"path": "", "sha256": ""}
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {"path": str(resolved), "sha256": sha256_file(resolved)}


def validate_arguments(arguments: argparse.Namespace) -> None:
    exact = {
        "--camera-ids must be 0-15": arguments.camera_ids == "0-15",
        "--front-id does not match camera mode": arguments.front_id
        == (16 if arguments.front_camera_json else 8),
        "--ga-timestep must be 0": arguments.ga_timestep == 0,
        "--max-opacity must be exactly 0.995": abs(
            arguments.max_opacity - 0.995
        )
        <= 1.0e-12,
    }
    failed = [message for message, passed in exact.items() if not passed]
    if failed:
        raise FirstSurfaceError("; ".join(failed))
    if arguments.expected_source_iteration < 0:
        raise FirstSurfaceError("--expected-source-iteration cannot be negative")
    if not arguments.required_source_run_tag:
        raise FirstSurfaceError("--required-source-run-tag cannot be empty")
    if arguments.phase_a_epochs <= 0 or arguments.phase_b_epochs <= 0:
        raise FirstSurfaceError("both phases require at least one epoch")
    positive = (
        "phase_a_sh0_lr",
        "phase_b_sh0_lr",
        "phase_b_opacity_lr",
        "rgb_weight",
        "coverage_weight",
    )
    if any(float(getattr(arguments, name)) <= 0.0 for name in positive):
        raise FirstSurfaceError("learning rates and loss weights must be positive")
    if not 0.0 < arguments.alpha_floor < 1.0:
        raise FirstSurfaceError("--alpha-floor must be in (0, 1)")
    if arguments.min_deficit <= 0.0:
        raise FirstSurfaceError("--min-deficit must be positive")
    if (
        arguments.surface_depth_band <= 0.0
        or arguments.max_local_depth_range <= 0.0
    ):
        raise FirstSurfaceError("depth thresholds must be positive")
    if not 0.0 < arguments.mesh_fg_threshold <= 1.0:
        raise FirstSurfaceError("--mesh-fg-threshold must be in (0, 1]")
    if arguments.boundary_margin < 0:
        raise FirstSurfaceError("--boundary-margin cannot be negative")
    if not 0.0 <= arguments.front_reliable_threshold <= 1.0:
        raise FirstSurfaceError("--front-reliable-threshold must be in [0, 1]")
    if not 0.0 <= arguments.mass_epsilon <= 1.0e-7:
        raise FirstSurfaceError("--mass-epsilon must be in [0, 1e-7]")
    if arguments.max_mass_conservation_relative_error <= 0.0:
        raise FirstSurfaceError("mass-conservation tolerance must be positive")

    for value in (
        arguments.checkpoint,
        arguments.front_image,
        arguments.front_reliable_protect_mask,
        arguments.textured_mesh_obj,
    ):
        if not Path(value).is_file():
            raise FileNotFoundError(value)
    for name in (
        "vhap_param",
        "front_camera_json",
        "front_motion_npz",
        "side_motion_npz",
        "template_mesh",
    ):
        value = getattr(arguments, name)
        if value and not Path(value).is_file():
            raise FileNotFoundError(value)
    if not Path(arguments.source_path).is_dir():
        raise NotADirectoryError(arguments.source_path)
    if checkpoint_iteration(arguments.checkpoint) != arguments.expected_source_iteration:
        raise FirstSurfaceError("source checkpoint iteration mismatch")
    destinations = {
        str(Path(arguments.checkpoint).resolve()),
        str(Path(arguments.color_checkpoint).resolve()),
        str(Path(arguments.joint_checkpoint).resolve()),
    }
    if len(destinations) != 3:
        raise FirstSurfaceError(
            "source, color-only, and joint checkpoints must be distinct"
        )


def load_backend_arguments(arguments: argparse.Namespace, output_dir: Path) -> Any:
    """Translate the typed EMMS command into the detached renderer namespace."""

    return SimpleNamespace(
        checkpoint=arguments.checkpoint,
        source_path=arguments.source_path,
        out_dir=str(output_dir),
        vhap_param=arguments.vhap_param,
        vhap_template_mesh="",
        flame_motion_source_dir="",
        flame_motion_fields="",
        ga_mv_camera_ids=arguments.camera_ids,
        ga_mv_timestep=arguments.ga_timestep,
        ga_mv_front_camera_ids=(
            "" if arguments.front_camera_json else str(arguments.front_id)
        ),
        ga_mv_front_gt_path=arguments.front_image,
        ga_mv_extra_front_camera_json=arguments.front_camera_json,
        ga_mv_front_motion_npz=arguments.front_motion_npz,
        ga_mv_front_motion_fields=arguments.front_motion_fields,
        ga_mv_side_motion_npz=arguments.side_motion_npz,
        ga_mv_side_motion_fields=arguments.side_motion_fields,
        white_background=True,
    )


__all__ = [
    "FIXED_GLOBAL_ATTRIBUTES",
    "FirstSurfaceError",
    "GAUSSIAN_ATTRIBUTES",
    "checkpoint_iteration",
    "file_provenance",
    "load_backend_arguments",
    "sha256_file",
    "validate_arguments",
]
