"""Qualified Gaussian optimizer freeze-flag dispatch."""

from emma.algorithms.routecore_freeze import freeze_gaussian_param_groups


def apply_gaussian_freeze_flags(gaussians, args):
    if args.freeze_gs_geometry:
        freeze_gaussian_param_groups(gaussians, ["xyz", "scaling", "rotation", "opacity"])
    if args.freeze_gs_spatial:
        freeze_gaussian_param_groups(gaussians, ["xyz", "scaling", "rotation"])
    if args.freeze_gs_xyz:
        freeze_gaussian_param_groups(gaussians, ["xyz"])
    if getattr(args, "freeze_gs_scaling", False):
        freeze_gaussian_param_groups(gaussians, ["scaling"])
    if args.freeze_gs_features:
        freeze_gaussian_param_groups(gaussians, ["f_dc", "f_rest"])
    if getattr(args, "freeze_gs_sh_rest", False):
        freeze_gaussian_param_groups(gaussians, ["f_rest"])
    if args.freeze_gs_opacity:
        freeze_gaussian_param_groups(gaussians, ["opacity"])


__all__ = ["apply_gaussian_freeze_flags"]
