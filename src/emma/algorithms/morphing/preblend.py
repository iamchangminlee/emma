"""Apply deterministic route-selected target-local XYZ pretransport."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch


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


def _load_vector(path: Path, count: int, name: str) -> np.ndarray:
    value = np.load(path).astype(np.float32).reshape(-1)
    if value.shape[0] < count:
        raise PreblendError(
            f"{name} N={value.shape[0]} is shorter than checkpoint N={count}: {path}"
        )
    return value[:count]


def build_preblend(
    *,
    source_checkpoint: Path,
    target_local: Path,
    transport_mask: Path,
    source_preservation_mask: Path,
    output: Path,
    blend: float,
    transport_floor: float,
    source_preservation_max: float,
) -> None:
    """Move editable Gaussian centers toward their corresponding target locations."""
    if not 0 <= blend <= 1:
        raise PreblendError("blend must be between zero and one")
    model, _ = _load_model(source_checkpoint)
    xyz = model[1].detach().cpu().float()
    count = int(xyz.shape[0])

    target = np.load(target_local).astype(np.float32)
    if target.ndim != 2 or target.shape[1] != 3 or target.shape[0] < count:
        raise PreblendError(
            f"target-local must be [N,3] with N >= {count}, got {target.shape}"
        )
    target_tensor = torch.from_numpy(target[:count])
    transport = _load_vector(transport_mask, count, "transport mask")
    source_preservation = _load_vector(
        source_preservation_mask, count, "src_pres mask"
    )
    selected = (transport >= float(transport_floor)) & (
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
