"""Thin binding to the pinned GaussianAvatar FLAME LBS primitive."""

from __future__ import annotations

from emma.external.gaussian_avatar import gaussian_avatar_symbol


LBS_SHA256 = "132c9266bd79d7c68a39e225910ca251bcb9664ae3a8409eb5454b0b9c02afb8"
vertices2joints = gaussian_avatar_symbol(
    "flame_model.lbs", "vertices2joints", sha256=LBS_SHA256
)


__all__ = ["LBS_SHA256", "vertices2joints"]
