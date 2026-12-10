"""Apply deterministic route-selected target-local XYZ pretransport."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


class PreblendError(RuntimeError):
    """Raised when a preblend input violates the frozen checkpoint contract."""


def parse_blends(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise PreblendError("at least one blend is required")
    if any(value < 0.0 or value > 1.0 for value in values):
        raise PreblendError("blends must be in [0, 1]")
    return values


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


def _distance_stats(distance: np.ndarray) -> dict[str, float]:
    if distance.size == 0:
        return {"mean": 0.0, "median": 0.0, "p90": 0.0, "max": 0.0}
    return {
        "mean": float(distance.mean()),
        "median": float(np.median(distance)),
        "p90": float(np.quantile(distance, 0.90)),
        "max": float(distance.max()),
    }


def build_preblend(
    *,
    source_checkpoint: Path,
    target_local: Path,
    transport_mask: Path,
    source_preservation_mask: Path,
    output_dir: Path,
    blends: str = "0.5",
    transport_floor: float = 0.5,
    source_preservation_max: float = 0.25,
    save_device: str = "cuda",
) -> dict[str, Any]:
    """Create no-optimization pretransport checkpoints in a fresh directory."""

    model, source_iteration = _load_model(source_checkpoint)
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
    selected_ids = np.flatnonzero(selected).astype(np.int64)

    output_dir.mkdir(parents=True, exist_ok=False)
    np.save(output_dir / "selected_ids.npy", selected_ids)
    np.save(output_dir / "selected_mask.npy", selected.astype(np.float32))

    source_distance = torch.linalg.norm(
        xyz[selected_tensor] - target_tensor[selected_tensor], dim=1
    ).numpy()
    summary: dict[str, Any] = {
        "source_checkpoint": str(source_checkpoint.resolve()),
        "source_iteration": source_iteration,
        "source_count": count,
        "transport_floor": float(transport_floor),
        "src_pres_max": float(source_preservation_max),
        "selected_count": int(selected.sum()),
        "selected_fraction": float(selected.mean()),
        "source_target_distance": _distance_stats(source_distance),
        "variants": {},
    }

    for blend in parse_blends(blends):
        output_model = [
            value.to(save_device) if torch.is_tensor(value) else value
            for value in model
        ]
        output_xyz = xyz.clone()
        output_xyz[selected_tensor] = torch.lerp(
            xyz[selected_tensor], target_tensor[selected_tensor], float(blend)
        )
        output_model[1] = output_xyz.to(save_device)

        tag = f"blend_{int(round(blend * 100)):03d}"
        output_path = output_dir / f"{tag}.pth"
        torch.save((tuple(output_model), 0), output_path)

        final_distance = torch.linalg.norm(
            output_xyz[selected_tensor] - target_tensor[selected_tensor], dim=1
        ).numpy()
        summary["variants"][tag] = {
            "blend": float(blend),
            "checkpoint": str(output_path.resolve()),
            "target_distance": _distance_stats(final_distance),
        }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--target-local", type=Path, required=True)
    parser.add_argument("--transport-mask", type=Path, required=True)
    parser.add_argument("--src-pres-mask", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--blends", default="0,0.25,0.5,0.75,1.0")
    parser.add_argument("--transport-floor", type=float, default=0.5)
    parser.add_argument("--src-pres-max", type=float, default=0.25)
    parser.add_argument("--save-device", default="cuda")
    arguments = parser.parse_args(argv)
    summary = build_preblend(
        source_checkpoint=arguments.source_checkpoint,
        target_local=arguments.target_local,
        transport_mask=arguments.transport_mask,
        source_preservation_mask=arguments.src_pres_mask,
        output_dir=arguments.output_dir,
        blends=arguments.blends,
        transport_floor=arguments.transport_floor,
        source_preservation_max=arguments.src_pres_max,
        save_device=arguments.save_device,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["PreblendError", "build_preblend", "main", "parse_blends"]
