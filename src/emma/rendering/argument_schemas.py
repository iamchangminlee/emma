"""Thin bindings to the pinned GaussianAvatar argument schema classes."""

from __future__ import annotations

from emma.external.gaussian_avatar import gaussian_avatar_module


ARGUMENTS_SHA256 = "7612e50ef71718095133d8d1c791669243acb4d5568c192535b58b829790d492"
_arguments = gaussian_avatar_module("arguments", sha256=ARGUMENTS_SHA256)

GroupParams = _arguments.GroupParams
ParamGroup = _arguments.ParamGroup
ModelParams = _arguments.ModelParams
OptimizationParams = _arguments.OptimizationParams


__all__ = [
    "ARGUMENTS_SHA256",
    "GroupParams",
    "ModelParams",
    "OptimizationParams",
    "ParamGroup",
]
