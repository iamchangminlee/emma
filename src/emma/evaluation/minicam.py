"""Thin binding to the pinned GaussianAvatar ``MiniCam`` class."""

from __future__ import annotations

from emma.external.gaussian_avatar import gaussian_avatar_symbol


CAMERAS_SHA256 = "107e50ea09f2c8b7410dced876f9d746feba0c934405b805d45d8e22d38b899b"
MiniCam = gaussian_avatar_symbol(
    "scene.cameras", "MiniCam", sha256=CAMERAS_SHA256
)


__all__ = ["CAMERAS_SHA256", "MiniCam"]
