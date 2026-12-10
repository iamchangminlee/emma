"""Pure tensor routing operations used by canonical multi-view consistency.

The function bodies in this module preserve the detached optimizer's exact
operation order. They move or reshape tensors but own no renderer, RNG, or
optimizer state.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def canonical_mvc_target_tensor(target, key, ref, mode="bilinear"):
    value = target.get(key, None)
    if value is None:
        return None
    value = value.to(device=ref.device, dtype=ref.dtype)
    if value.shape[-2:] != ref.shape[-2:]:
        value = F.interpolate(
            value.unsqueeze(0),
            size=ref.shape[-2:],
            mode=mode,
            align_corners=False if mode == "bilinear" else None,
        ).squeeze(0)
    return value


def canonical_mvc_lowpass(image, kernel):
    kernel = int(kernel)
    if kernel <= 1:
        return image
    if kernel % 2 == 0:
        kernel += 1
    return F.avg_pool2d(image[None], kernel_size=kernel, stride=1, padding=kernel // 2)[0]


def canonical_mvc_sample_gaussian_scalar_from_render_ids(pkg, scalar_map, ref):
    if scalar_map is None or pkg is None or "gs_render_id" not in pkg:
        return None
    ids = pkg["gs_render_id"]
    ids = torch.nan_to_num(ids.float(), nan=-1.0).long()
    while ids.dim() > 2:
        ids = ids[0]
    if ids.shape[-2:] != ref.shape[-2:]:
        ids = (
            F.interpolate(
                ids[None, None].float(),
                size=ref.shape[-2:],
                mode="nearest",
            )
            .squeeze(0)
            .squeeze(0)
            .long()
        )
    n = int(scalar_map.shape[0])
    valid = (ids >= 0) & (ids < n)
    sampled = torch.zeros_like(ref[:1], dtype=ref.dtype, device=ref.device)
    if valid.any():
        sampled[0, valid] = scalar_map.to(device=ref.device, dtype=ref.dtype)[ids[valid]]
    return sampled.clamp(0.0, 1.0)


__all__ = [
    "canonical_mvc_lowpass",
    "canonical_mvc_sample_gaussian_scalar_from_render_ids",
    "canonical_mvc_target_tensor",
]
