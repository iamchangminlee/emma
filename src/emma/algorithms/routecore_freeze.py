"""Qualified optimizer-group freeze primitive for RouteCore."""

from __future__ import annotations


def freeze_gaussian_param_groups(gaussians, group_names):
    group_names = set(group_names)
    if not group_names or getattr(gaussians, "optimizer", None) is None:
        return

    frozen = []
    for group in gaussians.optimizer.param_groups:
        name = group.get("name")
        if name not in group_names:
            continue
        group["lr"] = 0.0
        for param in group.get("params", []):
            param.requires_grad_(False)
        frozen.append(name)

    if frozen:
        print(f"[INFO] Frozen Gaussian optimizer groups: {', '.join(frozen)}")


__all__ = ["freeze_gaussian_param_groups"]
