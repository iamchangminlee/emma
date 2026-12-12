"""Create trainable Gaussians and control optimizer parameters."""

from __future__ import annotations

import torch
from scene import FlameGaussianModel

from emma.algorithms.morphing.optimizer.rig.checkpoint import load_checkpoint
from emma.rendering.flame import replace_flame_shape_static_from_npz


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


@torch.no_grad()
def project_hair_to_skin(xyz, hair_mask):
    """Zero displacement along the bound face normal, preserving both tangents."""
    if xyz.ndim != 2 or xyz.shape[1] != 3 or hair_mask.shape != xyz.shape[:1]:
        raise ValueError("Hair projection requires one mask value per Gaussian and [N, 3] positions")
    selected = hair_mask.bool()
    before = xyz.clone()
    xyz[selected, 1] = 0.0
    if not torch.equal(xyz[~selected], before[~selected]) or not torch.equal(xyz[:, [0, 2]], before[:, [0, 2]]):
        raise RuntimeError("Hair projection changed protected positions or tangent coordinates")


def initialize_training(ga, args, dataset, opt):
    """Bind the checkpoint to the fitted head and restore its original motion controls."""
    gaussians = FlameGaussianModel(
        dataset.sh_degree, dataset.disable_flame_static_offset, dataset.not_finetune_flame_params
    )
    # Scene loads the motion sequence. Checkpoint restore initializes the optimizer.
    scene = ga.Scene(dataset, gaussians)
    load_checkpoint(gaussians, opt, args.checkpoint, args.different_data)
    replace_flame_shape_static_from_npz(gaussians, args.target_param)

    gaussians.active_sh_degree = 0
    freeze_gaussian_param_groups(gaussians, ["f_rest"])
    if args.freeze_gs_spatial:
        freeze_gaussian_param_groups(gaussians, ["xyz", "scaling", "rotation"])
    if args.freeze_gs_xyz:
        freeze_gaussian_param_groups(gaussians, ["xyz"])
    if args.freeze_gs_opacity:
        freeze_gaussian_param_groups(gaussians, ["opacity"])
    return gaussians, scene
