"""Create trainable Gaussians and control optimizer parameters."""

from __future__ import annotations

import torch

from scene import FlameGaussianModel, GaussianModel


def remember_optimizer_base_lrs(gaussians):
    if getattr(gaussians, "optimizer", None) is None:
        return
    for group in gaussians.optimizer.param_groups:
        group.setdefault("_canonical_mvc_base_lr", float(group.get("lr", 0.0)))


def apply_canonical_mvc_schedule(gaussians, args, iteration):
    if not getattr(args, "use_canonical_mvc_schedule", False):
        return
    if getattr(gaussians, "optimizer", None) is None:
        return

    stage1_end = int(getattr(args, "canonical_mvc_stage1_iters", 0))
    stage2_end = int(getattr(args, "canonical_mvc_stage2_iters", 0))
    if stage2_end < stage1_end:
        stage2_end = stage1_end

    if iteration <= stage1_end:
        stage = 1
    elif stage2_end > stage1_end and iteration <= stage2_end:
        stage = 2
    else:
        stage = 3

    mult_by_name = {
        "xyz": 1.0,
        "scaling": 1.0,
        "rotation": 1.0,
        "opacity": 1.0,
        "f_dc": 1.0,
        "f_rest": 1.0,
    }
    if stage == 1:
        mult_by_name.update({"xyz": 0.0, "scaling": 0.0, "rotation": 0.0, "opacity": 0.0})
    elif stage == 2:
        mult_by_name.update({
            "xyz": float(getattr(args, "canonical_mvc_stage2_xyz_lr_mult", 0.05)),
            "scaling": float(getattr(args, "canonical_mvc_stage2_scaling_lr_mult", 0.10)),
            "rotation": float(getattr(args, "canonical_mvc_stage2_rotation_lr_mult", 0.10)),
            "opacity": float(getattr(args, "canonical_mvc_stage2_opacity_lr_mult", 0.25)),
        })
    else:
        mult_by_name.update({
            "xyz": float(getattr(args, "canonical_mvc_stage3_xyz_lr_mult", 0.10)),
            "scaling": float(getattr(args, "canonical_mvc_stage3_scaling_lr_mult", 0.25)),
            "rotation": float(getattr(args, "canonical_mvc_stage3_rotation_lr_mult", 0.25)),
            "opacity": float(getattr(args, "canonical_mvc_stage3_opacity_lr_mult", 0.50)),
        })

    for group in gaussians.optimizer.param_groups:
        name = group.get("name", "")
        base_lr = float(group.get("_canonical_mvc_base_lr", group.get("lr", 0.0)))
        if name == "xyz":
            base_lr = float(group.get("lr", base_lr))
        group["lr"] = base_lr * float(mult_by_name.get(name, 1.0))

    if iteration in {1, stage1_end + 1, stage2_end + 1}:
        print(f"[CANON_MVC_SCHED][{iteration:06d}] stage={stage}")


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


def create_avatar_gaussians(dataset):
    """Create the Gaussian model variant requested by the dataset config."""
    if dataset.bind_to_mesh:
        return FlameGaussianModel(
            dataset.sh_degree,
            dataset.disable_flame_static_offset,
            dataset.not_finetune_flame_params,
        )
    return GaussianModel(dataset.sh_degree)
