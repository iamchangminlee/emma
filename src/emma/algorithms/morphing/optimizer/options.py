"""Inputs and per-pass settings for Gaussian morphing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


from emma.algorithms.editability.routes.materialize import ROUTE_OVERRIDE_FILENAMES as ROUTE_FILENAMES


class OptimizerContractError(RuntimeError):
    """Raised when a paper Optimizer launch is incomplete or ambiguous."""


@dataclass(frozen=True)
class OptimizerInputs:
    """Every path and camera value consumed by one GA optimizer process."""

    identity: str
    source_scene: Path
    source_checkpoint: Path
    initial_checkpoint: Path
    model_path: Path
    template_obj: Path
    target_param: Path
    target_texture_obj: Path
    front_gt: Path
    flame_motion_dir: Path
    front_camera_json: Path
    front_motion_npz: Path
    side_motion_npz: Path
    distribution_prior_dir: Path
    camera_ids: str
    front_camera_ids: str
    canonical_front_indices: str
    view_count: int
    motion_fields: str
    routes: Mapping[str, Path]


def resolve_route_paths(base_dir: Path, override_dir: Path) -> dict[str, Path]:
    """Resolve the complete 14-route set without padding or fallback roots."""

    result: dict[str, Path] = {}
    missing: list[str] = []
    for name, filename in ROUTE_FILENAMES.items():
        override = override_dir / filename
        base = base_dir / filename
        path = override if override.is_file() else base
        if not path.is_file() or path.is_symlink():
            missing.append(f"{name}: {override} or {base}")
        else:
            result[name] = path
    if missing:
        raise OptimizerContractError(
            "missing complete Optimizer route set:\n" + "\n".join(missing)
        )
    return result


def validate_inputs(inputs: OptimizerInputs) -> None:
    """Fail closed before constructing a scientific optimizer command."""

    required = {
        "source scene": inputs.source_scene,
        "source checkpoint": inputs.source_checkpoint,
        "initial checkpoint": inputs.initial_checkpoint,
        "template mesh": inputs.template_obj,
        "target parameter": inputs.target_param,
        "target texture mesh": inputs.target_texture_obj,
        "front target": inputs.front_gt,
        "FLAME motion directory": inputs.flame_motion_dir,
        "front camera": inputs.front_camera_json,
        "front motion": inputs.front_motion_npz,
        "side motion": inputs.side_motion_npz,
    }
    for label, path in required.items():
        if not path.exists() or path.is_symlink():
            raise OptimizerContractError(f"missing or unsafe {label}: {path}")
    if set(inputs.routes) != set(ROUTE_FILENAMES):
        raise OptimizerContractError("Optimizer inputs do not contain exactly 14 routes")
    for name, path in inputs.routes.items():
        if not path.is_file() or path.is_symlink():
            raise OptimizerContractError(f"missing or unsafe route {name}: {path}")
    if not inputs.distribution_prior_dir.is_dir() or inputs.distribution_prior_dir.is_symlink():
        raise OptimizerContractError(f"missing distribution prior: {inputs.distribution_prior_dir}")
