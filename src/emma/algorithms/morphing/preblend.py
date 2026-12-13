"""Apply deterministic route-selected target-local XYZ pretransport."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from emma.algorithms.morphing.routes.controls import build_route_controls


class PreblendError(RuntimeError):
    """Raised when a preblend input violates the frozen checkpoint contract."""


def _load_model(checkpoint: Path) -> tuple[list[Any], int]:
    # This SHA-bound detached checkpoint is trusted scientific input.  Explicit
    # loading preserves the old TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 contract.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, (tuple, list)) or len(payload) != 2:
        raise PreblendError(f"unsupported checkpoint payload: {checkpoint}")
    model, iteration = payload
    if not isinstance(model, (tuple, list)) or len(model) < 7:
        raise PreblendError(f"unsupported Gaussian model capture: {checkpoint}")
    if (
        not torch.is_tensor(model[1])
        or model[1].ndim != 2
        or model[1].shape[1] != 3
    ):
        raise PreblendError(
            "checkpoint local xyz must be [N,3], got "
            f"{getattr(model[1], 'shape', None)}"
        )
    return list(model), int(iteration)


def face_local_destination(xyz: np.ndarray) -> np.ndarray:
    """Project centers onto the triangle plane and limit tangent displacement."""
    target = xyz.copy()
    target[:, 1] = 0.0
    tangent = target[:, [0, 2]]
    distance = np.linalg.norm(tangent, axis=1)
    over = distance > 0.16
    tangent[over] *= (0.16 / np.maximum(distance[over], 1e-8))[:, None]
    target[:, [0, 2]] = tangent
    return target


def build_preblend(
    *,
    source_checkpoint: Path,
    route_dir: Path,
    controls_dir: Path,
    output: Path,
    blend: float,
    transport_floor: float,
    source_preservation_max: float,
) -> None:
    """Threshold geometry editability, then move selected centers by a fixed blend in face-local space."""
    if not 0 <= blend <= 1:
        raise PreblendError("blend must be between zero and one")
    model, _ = _load_model(source_checkpoint)
    xyz = model[1].detach().cpu().float()
    count = int(xyz.shape[0])

    if not bool(torch.isfinite(xyz).all()):
        raise PreblendError("checkpoint positions must be finite")
    geometry_edit, source_preservation = build_route_controls(route_dir, count, controls_dir)
    target_tensor = torch.from_numpy(face_local_destination(xyz.numpy()))
    selected = (geometry_edit >= float(transport_floor)) & (
        source_preservation <= float(source_preservation_max)
    )
    selected_tensor = torch.from_numpy(selected)
    output.parent.mkdir(parents=True, exist_ok=False)
    output_xyz = xyz.clone()
    output_xyz[selected_tensor] = torch.lerp(
        xyz[selected_tensor], target_tensor[selected_tensor], blend
    )
    model[1] = output_xyz
    capture = tuple(value.cuda() if torch.is_tensor(value) else value for value in model)
    torch.save((capture, 0), output)
