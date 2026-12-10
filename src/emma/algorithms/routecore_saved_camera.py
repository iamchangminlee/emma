"""Qualified saved-JSON MiniCam reconstruction for RouteCore."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


# Bound to detached ``scene.cameras.MiniCam`` only after the detached optimizer
# has completed its historical imports. Keeping the dependency explicit avoids
# importing the detached Scene package from the clean EMMS module itself.
MiniCam: Any = None


def build_minicam_from_saved_json(path, reference_cam):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    device = reference_cam.world_view_transform.device
    dtype = reference_cam.world_view_transform.dtype
    cam = MiniCam(
        width=int(data.get("width", data.get("image_width"))),
        height=int(data.get("height", data.get("image_height"))),
        fovy=float(data["fovy"]),
        fovx=float(data["fovx"]),
        znear=float(data.get("znear", getattr(reference_cam, "znear", 0.01))),
        zfar=float(data.get("zfar", getattr(reference_cam, "zfar", 100.0))),
        world_view_transform=torch.tensor(
            data["world_view_transform"], device=device, dtype=dtype
        ),
        full_proj_transform=torch.tensor(
            data["full_proj_transform"], device=device, dtype=dtype
        ),
        timestep=data.get("timestep", None),
    )
    return cam, str(data.get("image_path", "")), str(data.get("name", "saved_front"))


__all__ = ["MiniCam", "build_minicam_from_saved_json"]
