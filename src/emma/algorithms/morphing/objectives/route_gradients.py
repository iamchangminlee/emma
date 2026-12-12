"""Turn per-Gaussian editability into fixed gradient weights for one pass."""

from pathlib import Path

import torch

from emma.algorithms.morphing.routes.materialize import load_scalar_map


def load_routes(args, gaussians) -> dict[str, torch.Tensor]:
    """Read each map once. Source and child topologies must already match."""
    routes = {}
    count = len(gaussians._xyz)
    for name, filename in args.routes.items():
        path = Path(filename)
        values = load_scalar_map(path, count)
        routes[name] = torch.as_tensor(values, device=gaussians._xyz.device, dtype=torch.float32).clamp(0, 1)

    if args.stage in ("hair-appearance", "hair-surface"):
        # Hair appearance updates SH0 and opacity. Surface also fits scale and rotation.
        family = (routes["hair2skin"] >= 0.5).float()
        zero = torch.zeros_like(family)
        spatial = family if args.stage == "hair-surface" else zero
        return dict(hair2skin=family, src_pres=zero, geo_edit=spatial, app_edit=family, opacity_edit=family,
                    scale_expand=spatial, scale_shrink=spatial)
    return routes


def build_route_gradient_gates(routes, args):
    preserve = routes["src_pres"]
    editable = 1.0 - preserve
    locked = preserve >= args.gaussian_route_src_pres_hard_threshold

    def gate(weight, floor):
        return (weight.clamp_min(floor) * editable).masked_fill(locked, 0.0)

    return {
        "src_pres": preserve,
        "geo": gate(routes["geo_edit"], args.gaussian_route_geo_floor),
        "app": gate(routes["app_edit"], args.gaussian_route_app_floor),
        "opacity": gate(routes["opacity_edit"], args.gaussian_route_opacity_floor),
        "scale_expand": routes["scale_expand"] * editable,
        "scale_shrink": routes["scale_shrink"] * editable,
    }


def apply_route_gradient_gates(gaussians, gates):
    """Modulate gradients after backpropagation and before Adam."""
    for parameter, key in (
        (gaussians._xyz, "geo"),
        (gaussians._rotation, "geo"),
        (gaussians._features_dc, "app"),
        (gaussians._features_rest, "app"),
        (gaussians._opacity, "opacity"),
    ):
        if parameter.grad is not None:
            weight = gates[key].to(parameter.grad)
            shape = (len(weight),) + (1,) * (parameter.grad.ndim - 1)
            parameter.grad.mul_(weight.view(shape))

    # Adam subtracts the gradient, so negative log-scale gradients expand.
    gradient = gaussians._scaling.grad
    if gradient is not None:
        expand = gates["scale_expand"].to(gradient)[:, None]
        shrink = gates["scale_shrink"].to(gradient)[:, None]
        gradient.copy_(gradient.clamp(max=0) * expand + gradient.clamp(min=0) * shrink)
