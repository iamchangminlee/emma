from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export source identity and motion for VHAP initialization.")
    parser.add_argument("--checkpoint", required=True, help="Source human GaussianAvatar checkpoint.")
    parser.add_argument("--source-path", required=True, help="GaussianAvatar source export folder.")
    parser.add_argument("--output-npz", required=True)
    parser.add_argument("--ga-timestep", type=int, default=0)
    return parser.parse_args()


def pick_timestep(arr: torch.Tensor, timestep: int) -> torch.Tensor:
    if arr.ndim == 0:
        return arr.detach().clone()
    if arr.ndim >= 1 and arr.shape[0] > 1:
        return arr[min(max(int(timestep), 0), int(arr.shape[0]) - 1)].detach().clone()
    if arr.ndim >= 1 and arr.shape[0] == 1:
        return arr[0].detach().clone()
    return arr.detach().clone()


def as_np(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().cpu().numpy().astype(np.float32)


def main() -> None:
    args = parse_args()
    out_npz = Path(args.output_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    from emma.preprocessing.tools.texture import load_source_scene

    gaussians, _ = load_source_scene(args, out_npz.parent)
    flame = gaussians.flame_param
    if flame is None:
        raise RuntimeError("The checkpoint did not load FLAME parameters.")
    if "shape" not in flame or "static_offset" not in flame:
        raise RuntimeError("The checkpoint must contain flame_param['shape'] and flame_param['static_offset'].")

    shape = flame["shape"].detach().clone()
    if shape.ndim > 1:
        shape = pick_timestep(shape, args.ga_timestep)
    static_offset = flame["static_offset"].detach().clone()
    if static_offset.ndim == 2:
        static_offset = static_offset.unsqueeze(0)
    elif static_offset.ndim == 3 and static_offset.shape[0] != 1:
        static_offset = pick_timestep(static_offset, args.ga_timestep).unsqueeze(0)

    expr_dim = int(flame.get("expr", torch.zeros(1, 100)).shape[-1])
    motion = {
        "rotation": np.zeros((1, 3), np.float32),
        "translation": np.zeros((1, 3), np.float32),
        "neck_pose": np.zeros((1, 3), np.float32),
        "jaw_pose": np.zeros((1, 3), np.float32),
        "eyes_pose": np.zeros((1, 6), np.float32),
        "expr": np.zeros((1, expr_dim), np.float32),
    }
    for key in motion:
        if key in flame:
            value = pick_timestep(flame[key], args.ga_timestep)
            motion[key] = as_np(value).reshape(1, -1)

    lights = np.zeros((9, 3), np.float32)
    lights[0, :] = math.sqrt(4.0 * math.pi)

    payload = {
        **motion,
        "shape": as_np(shape).reshape(-1),
        "static_offset": as_np(static_offset),
        "lights": lights,
        "focal_length": np.array([1.5], dtype=np.float32),
    }
    np.savez(out_npz, **payload)


if __name__ == "__main__":
    main()
