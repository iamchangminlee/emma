"""Thin binding to the pinned GaussianAvatar RGB renderer."""

from __future__ import annotations

from emma.external.gaussian_avatar import gaussian_avatar_module


GAUSSIAN_RENDERER_SHA256 = (
    "8320e631a7de471bed4579cbae7389fbbd28a30f4add0493f2bf763955e96d0a"
)
_renderer = gaussian_avatar_module(
    "gaussian_renderer", sha256=GAUSSIAN_RENDERER_SHA256
)

render = _renderer.render


__all__ = ["GAUSSIAN_RENDERER_SHA256", "render"]
