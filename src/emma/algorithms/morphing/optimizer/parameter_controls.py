"""Freeze optimizer groups and configure active spherical harmonics."""





import torch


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


@torch.no_grad()
def apply_sh_control_flags(gaussians, args):
    target_degree = int(getattr(args, "force_active_sh_degree", -1))
    if target_degree >= 0:
        max_degree = int(getattr(gaussians, "max_sh_degree", target_degree))
        gaussians.active_sh_degree = max(0, min(target_degree, max_degree))
        print(f"[INFO] Forced active SH degree: {gaussians.active_sh_degree}")
    if getattr(args, "zero_sh_rest_on_start", False):
        feats = getattr(gaussians, "_features_rest", None)
        if feats is not None:
            feats.zero_()
            print("[INFO] Zeroed SH rest features on start")
