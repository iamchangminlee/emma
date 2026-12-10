"""Thin bindings to pinned GaussianAvatar static-offset methods."""

from __future__ import annotations

from emma.external.gaussian_avatar import gaussian_avatar_module


FLAME_GAUSSIAN_MODEL_SHA256 = (
    "6a0added1af840b3fd244301fcea1f1425df104e47c197fbf53e2a18399afcd4"
)
_model_module = gaussian_avatar_module(
    "scene.flame_gaussian_model", sha256=FLAME_GAUSSIAN_MODEL_SHA256
)
_model = _model_module.FlameGaussianModel

get_base_static_offset = _model.get_base_static_offset
get_delta_static_offset = _model.get_delta_static_offset
get_total_static_offset = _model.get_total_static_offset


__all__ = [
    "FLAME_GAUSSIAN_MODEL_SHA256",
    "get_base_static_offset",
    "get_delta_static_offset",
    "get_total_static_offset",
]
