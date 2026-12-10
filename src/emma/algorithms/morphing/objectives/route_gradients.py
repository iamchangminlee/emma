"""Per-Gaussian editability routing applied immediately before Adam.

Render-space masks determine where image losses are measured.  These gates
determine which Gaussian attributes may respond to those losses.  Keeping the
route loader, immutable gate construction, and in-place gradient operation
separate makes the paper mechanism inspectable without changing its order in
the optimizer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


class RouteGradientError(RuntimeError):
    """Raised when a production route cannot be applied without ambiguity."""


_ROUTE_SPECS = (
    ("src_pres", "gaussian_route_src_pres_path", 0.0, "gradient_route_src_pres"),
    ("geo_edit", "gaussian_route_geo_edit_path", 1.0, "gradient_route_geo_edit"),
    ("app_edit", "gaussian_route_app_edit_path", 1.0, "gradient_route_app_edit"),
    (
        "opacity_edit",
        "gaussian_route_opacity_edit_path",
        1.0,
        "gradient_route_opacity_edit",
    ),
    (
        "scale_expand",
        "gaussian_route_scale_expand_path",
        0.0,
        "gradient_route_scale_expand",
    ),
    (
        "scale_shrink",
        "gaussian_route_scale_shrink_path",
        0.0,
        "gradient_route_scale_shrink",
    ),
)


def _point_count(gaussians: Any) -> int:
    return int(gaussians.get_xyz.shape[0])


@torch.no_grad()
def load_exact_scalar_route(
    path: str | Path,
    *,
    count: int,
    device: torch.device,
    default: float,
    name: str,
) -> torch.Tensor:
    """Load one float32 scalar per Gaussian with the historical clamp."""

    route_path = Path(str(path or ""))
    if not str(path or ""):
        raise RouteGradientError(f"missing {name} path")
    if not route_path.is_file() or route_path.is_symlink():
        raise RouteGradientError(f"missing or unsafe {name}: {route_path}")
    values = np.load(route_path).astype(np.float32).reshape(-1)
    if int(values.shape[0]) != count:
        raise RouteGradientError(
            f"{name} cardinality mismatch: {route_path} has N={values.shape[0]}, "
            f"expected N={count}; production routes are never padded or truncated"
        )
    result = torch.full((count,), float(default), dtype=torch.float32, device=device)
    if count:
        result[:] = torch.from_numpy(values).to(device=device, dtype=torch.float32).clamp(
            0.0, 1.0
        )
    print(
        f"[INFO] Loaded {name}: path={route_path}, values={values.shape[0]}, "
        f"N={count}, mean={float(result.mean().item()):.4f}, "
        f"min={float(result.min().item()):.4f}, "
        f"max={float(result.max().item()):.4f}"
    )
    return result


def load_route_inventory(gaussians: Any, args: Any) -> dict[str, torch.Tensor]:
    """Load the six exact routes consumed by gradient modulation."""

    count = _point_count(gaussians)
    device = gaussians._xyz.device
    return {
        key: load_exact_scalar_route(
            getattr(args, argument, ""),
            count=count,
            device=device,
            default=default,
            name=name,
        )
        for key, argument, default, name in _ROUTE_SPECS
    }


def build_route_gradient_gates(
    routes: Mapping[str, torch.Tensor], args: Any
) -> dict[str, torch.Tensor | bool]:
    """Construct immutable attribute gates from the six scalar routes."""

    required = {spec[0] for spec in _ROUTE_SPECS}
    missing = sorted(required.difference(routes))
    if missing:
        raise RouteGradientError(f"incomplete gradient-route inventory: {missing}")
    src_pres = routes["src_pres"]
    geo_edit = routes["geo_edit"]
    app_edit = routes["app_edit"]
    opacity_edit = routes["opacity_edit"]
    scale_expand = routes["scale_expand"]
    scale_shrink = routes["scale_shrink"]

    hard_threshold = float(
        getattr(args, "gaussian_route_src_pres_hard_threshold", 0.5)
    )
    hard_preserve = src_pres >= hard_threshold
    soft_editable = (1.0 - src_pres).clamp(0.0, 1.0)
    uniform = bool(getattr(args, "gaussian_route_uniform_target_weights", False))

    if uniform:
        active_sum = soft_editable.sum().clamp_min(1.0e-8)
        mean_geo = (soft_editable * geo_edit).sum() / active_sum
        mean_app = (soft_editable * app_edit).sum() / active_sum
        geo_used = mean_geo.expand_as(geo_edit).clone()
        app_used = mean_app.expand_as(app_edit).clone()
        print(
            f"[UNIFORM_TARGET_WEIGHTS] mean_geo={float(mean_geo):.6f} "
            f"mean_app={float(mean_app):.6f} active_mass={float(active_sum):.2f}"
        )
    else:
        geo_used = geo_edit
        app_used = app_edit

    def make_gate(route: torch.Tensor, floor: float) -> torch.Tensor:
        gate = torch.maximum(
            route.clamp(0.0, 1.0), torch.full_like(route, float(floor))
        )
        gate = gate * soft_editable
        gate[hard_preserve] = 0.0
        return gate.detach()

    return {
        "src_pres": src_pres.detach(),
        "hard_preserve": hard_preserve.detach(),
        "geo_raw": geo_edit.detach(),
        "geo": make_gate(
            geo_used,
            0.0 if uniform else getattr(args, "gaussian_route_geo_floor", 0.15),
        ),
        "app": make_gate(
            app_used,
            0.0 if uniform else getattr(args, "gaussian_route_app_floor", 0.10),
        ),
        "uniform_target_weights": uniform,
        "opacity": make_gate(
            opacity_edit, getattr(args, "gaussian_route_opacity_floor", 0.25)
        ),
        "scale_expand": (scale_expand.clamp(0.0, 1.0) * soft_editable).detach(),
        "scale_shrink": (scale_shrink.clamp(0.0, 1.0) * soft_editable).detach(),
    }


def _apply_gate(param: torch.Tensor | None, gate: torch.Tensor) -> None:
    if param is None or param.grad is None:
        return
    count = min(int(param.grad.shape[0]), int(gate.shape[0]))
    full = torch.ones(
        (int(param.grad.shape[0]),), device=param.grad.device, dtype=param.grad.dtype
    )
    full[:count] = gate[:count].to(device=param.grad.device, dtype=param.grad.dtype)
    while full.dim() < param.grad.dim():
        full = full.unsqueeze(-1)
    param.grad.mul_(full)


def apply_route_gradient_gates(
    gaussians: Any, gates: Mapping[str, torch.Tensor | bool], args: Any
) -> None:
    """Apply cached route gates in the historical parameter and sign order."""

    _apply_gate(getattr(gaussians, "_xyz", None), gates["geo"])
    _apply_gate(getattr(gaussians, "_rotation", None), gates["geo"])
    _apply_gate(getattr(gaussians, "_features_dc", None), gates["app"])
    _apply_gate(getattr(gaussians, "_features_rest", None), gates["app"])
    _apply_gate(getattr(gaussians, "_opacity", None), gates["opacity"])

    lineage = getattr(gaussians, "_selective_app_split_lineage", None)
    features_only = bool(
        getattr(args, "selective_app_split_features_only", False)
    ) and lineage is not None
    split_mask = None
    if features_only:
        split_mask = lineage.to(device=gaussians._xyz.device) > 0.5
        for param in (
            getattr(gaussians, "_xyz", None),
            getattr(gaussians, "_rotation", None),
            getattr(gaussians, "_opacity", None),
        ):
            if param is None or param.grad is None:
                continue
            count = min(int(param.grad.shape[0]), int(split_mask.shape[0]))
            indices = torch.nonzero(split_mask[:count], as_tuple=False).squeeze(-1)
            if indices.numel() > 0:
                param.grad[indices] = 0

    scaling = getattr(gaussians, "_scaling", None)
    if scaling is None or scaling.grad is None:
        return
    expand_gate = gates["scale_expand"]
    shrink_gate = gates["scale_shrink"]
    count = min(
        int(scaling.grad.shape[0]),
        int(expand_gate.shape[0]),
        int(shrink_gate.shape[0]),
    )
    gradient = scaling.grad[:count]
    expand = expand_gate[:count].to(device=gradient.device, dtype=gradient.dtype)
    shrink = shrink_gate[:count].to(device=gradient.device, dtype=gradient.dtype)
    while expand.dim() < gradient.dim():
        expand = expand.unsqueeze(-1)
        shrink = shrink.unsqueeze(-1)
    # Adam subtracts gradients: a negative log-scale gradient expands, while a
    # positive gradient shrinks.  The two directions intentionally use
    # different routes.
    scaling.grad[:count] = (
        gradient.clamp(max=0.0) * expand + gradient.clamp(min=0.0) * shrink
    )
    if count < int(scaling.grad.shape[0]):
        scaling.grad[count:].zero_()
    if features_only and split_mask is not None:
        lineage_count = min(int(scaling.grad.shape[0]), int(split_mask.shape[0]))
        indices = torch.nonzero(
            split_mask[:lineage_count], as_tuple=False
        ).squeeze(-1)
        if indices.numel() > 0:
            scaling.grad[indices] = 0


def _log_gradient_gates(
    gates: Mapping[str, torch.Tensor | bool], *, iteration: int
) -> None:
    print(
        f"[PER_GAUSSIAN_ROUTE_GRAD][{iteration:06d}] "
        f"hard_preserve={int(gates['hard_preserve'].sum().item())}/"
        f"{int(gates['hard_preserve'].numel())} "
        f"geo={float(gates['geo'].mean().item()):.4f} "
        f"app={float(gates['app'].mean().item()):.4f} "
        f"opacity={float(gates['opacity'].mean().item()):.4f} "
        f"scale_expand={float(gates['scale_expand'].mean().item()):.4f} "
        f"scale_shrink={float(gates['scale_shrink'].mean().item()):.4f}"
    )


def apply_per_gaussian_route_gradients(
    gaussians: Any, args: Any, iteration: int
) -> dict[str, torch.Tensor | bool] | None:
    """Drop-in numerical boundary used after backward and before Adam."""

    if not bool(getattr(args, "use_per_gaussian_route_gradients", False)):
        return None
    cache = getattr(gaussians, "_per_gaussian_route_gradient_cache", None)
    if cache is None:
        cache = build_route_gradient_gates(load_route_inventory(gaussians, args), args)
        gaussians._per_gaussian_route_gradient_cache = cache
    apply_route_gradient_gates(gaussians, cache, args)
    interval = max(1, int(getattr(args, "gaussian_route_grad_log_interval", 100)))
    if (
        iteration == 1
        or iteration % interval == 0
        or iteration == int(getattr(args, "soap_iterations", -1))
    ):
        _log_gradient_gates(cache, iteration=iteration)
    return cache


__all__ = [
    "RouteGradientError",
    "apply_per_gaussian_route_gradients",
    "apply_route_gradient_gates",
    "build_route_gradient_gates",
    "load_exact_scalar_route",
    "load_route_inventory",
]
