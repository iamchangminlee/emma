"""Canonical-MVC target device caching preserved from RouteCore."""

from __future__ import annotations

import torch


@torch.no_grad()
def cache_canonical_mvc_targets_on_device(targets, device):
    if targets is None:
        return None
    tensor_count = 0
    byte_count = 0
    for target in targets:
        for key, value in list(target.items()):
            if not torch.is_tensor(value):
                continue
            if value.is_floating_point():
                value = value.to(device=device, dtype=torch.float32)
            else:
                value = value.to(device=device)
            target[key] = value
            tensor_count += 1
            byte_count += value.numel() * value.element_size()
    print(
        f"[INFO] Cached canonical MVC targets on {device}: "
        f"tensors={tensor_count}, memory={byte_count / (1024 ** 2):.1f} MiB"
    )
    return targets


__all__ = ["cache_canonical_mvc_targets_on_device"]
