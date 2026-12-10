"""Optimizer-group learning-rate schedule used by RouteCore."""

from __future__ import annotations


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


__all__ = [
    "apply_canonical_mvc_schedule",
    "remember_optimizer_base_lrs",
]
