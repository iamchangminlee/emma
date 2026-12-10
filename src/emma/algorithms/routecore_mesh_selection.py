"""Thin binding to the pinned GaussianAvatar mesh-selection method."""

from __future__ import annotations

from emma.external.gaussian_avatar import gaussian_avatar_module


FLAME_GAUSSIAN_MODEL_SHA256 = (
    "6a0added1af840b3fd244301fcea1f1425df104e47c197fbf53e2a18399afcd4"
)
_model_module = gaussian_avatar_module(
    "scene.flame_gaussian_model", sha256=FLAME_GAUSSIAN_MODEL_SHA256
)

select_mesh_by_timestep = (
    _model_module.FlameGaussianModel.select_mesh_by_timestep
)


__all__ = ["FLAME_GAUSSIAN_MODEL_SHA256", "select_mesh_by_timestep"]
