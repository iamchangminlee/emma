"""Qualified native RouteCore GA-scene motion-pose loading primitive."""

from __future__ import annotations

import os

import numpy as np
import torch


def load_ga_scene_motion_pose(npz_path, fields):
    npz_path = str(npz_path or "")
    if not npz_path:
        return None
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"GA-scene motion npz not found: {npz_path}")
    selected = {
        token.strip()
        for token in str(fields or "").replace(";", ",").split(",")
        if token.strip()
    }
    data = np.load(npz_path)
    pose = {}
    for key in ("translation", "rotation", "neck_pose", "jaw_pose", "eyes_pose", "expr"):
        if key not in selected or key not in data:
            continue
        value = data[key]
        if value.ndim > 1 and value.shape[0] == 1:
            value = value[0]
        pose[key] = torch.from_numpy(value).float().cuda()
    if not pose:
        raise RuntimeError(
            f"No requested FLAME motion fields found in {npz_path}: {sorted(selected)}"
        )
    return pose


__all__ = ["load_ga_scene_motion_pose"]
