"""Load target images and scalar or vector maps on the Gaussian topology."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import ToTensor


def load_rgb_tensor_resized(path, width, height):
    image = Image.open(path).convert("RGB")
    if image.size != (int(width), int(height)):
        image = image.resize((int(width), int(height)), Image.Resampling.LANCZOS)
    return ToTensor()(image).to("cuda")


@torch.no_grad()
def load_static_gaussian_scalar_map(
    path, gaussians, device, default=0.0, name="gaussian_map", value_range=(0.0, 1.0),
    require_exact=False,
):
    """Load one scalar per Gaussian.

    Route/confidence maps use the default [0, 1] range. Physical quantities
    such as source log-scale must pass value_range=None to retain signed
    values.
    """
    path = str(path or "")
    if not path:
        return None
    arr = np.load(path).astype(np.float32).reshape(-1)
    n = int(gaussians.get_xyz.shape[0])
    if require_exact and int(arr.shape[0]) != n:
        raise RuntimeError(
            f"{name} cardinality mismatch: {path} has N={arr.shape[0]}, expected N={n}; "
            "production routes are never padded or truncated"
        )
    out = torch.full((n,), float(default), dtype=torch.float32, device=device)
    m = min(n, int(arr.shape[0]))
    if m > 0:
        values = torch.from_numpy(arr[:m]).to(device=device, dtype=torch.float32)
        if value_range is not None:
            values = values.clamp(float(value_range[0]), float(value_range[1]))
        out[:m] = values
    print(
        f"[INFO] Loaded {name}: path={path}, values={arr.shape[0]}, N={n}, "
        f"mean={float(out.mean().item()):.4f}, min={float(out.min().item()):.4f}, "
        f"max={float(out.max().item()):.4f}"
    )
    return out


@torch.no_grad()
def load_static_gaussian_rgb_map(
    path, gaussians, device, default=0.5, name="gaussian_rgb_map", value_range=(0.0, 1.0)
):
    path = str(path or "")
    if not path:
        return None
    arr = np.load(path).astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise RuntimeError(f"{name} must have shape [N,3], got {arr.shape}: {path}")
    n = int(gaussians.get_xyz.shape[0])
    out = torch.full((n, 3), float(default), dtype=torch.float32, device=device)
    m = min(n, int(arr.shape[0]))
    if m > 0:
        values = torch.from_numpy(arr[:m]).to(device=device, dtype=torch.float32)
        if value_range is not None:
            values = values.clamp(float(value_range[0]), float(value_range[1]))
        out[:m] = values
    mean_rgb = out.mean(dim=0).detach().cpu().numpy().round(4).tolist()
    print(f"[INFO] Loaded {name}: path={path}, values={arr.shape[0]}, N={n}, mean_rgb={mean_rgb}")
    return out
