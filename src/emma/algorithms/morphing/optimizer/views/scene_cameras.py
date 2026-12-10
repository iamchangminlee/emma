"""RouteCore GA-scene camera metadata and split traversal."""

from __future__ import annotations


def parse_ga_scene_camera_id(cam):
    name = str(getattr(cam, "image_name", "") or "")
    try:
        return int(name.rsplit("_", 1)[-1])
    except Exception:
        return None


def parse_ga_scene_timestep(cam):
    timestep = getattr(cam, "timestep", None)
    if timestep is not None:
        return int(timestep)
    name = str(getattr(cam, "image_name", "") or "")
    try:
        return int(name.split("_", 1)[0])
    except Exception:
        return None


def iter_ga_scene_cameras_all_splits(scene):
    out = []
    for split_name, table_name in (
        ("train", "train_cameras"),
        ("val", "val_cameras"),
        ("test", "test_cameras"),
    ):
        table = getattr(scene, table_name, {}) or {}
        for cam in table.get(1.0, []):
            out.append((split_name, cam))
    return out


__all__ = [
    "iter_ga_scene_cameras_all_splits",
    "parse_ga_scene_camera_id",
    "parse_ga_scene_timestep",
]
