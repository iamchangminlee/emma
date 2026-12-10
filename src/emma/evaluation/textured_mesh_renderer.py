"""Thin bindings to the pinned GaussianAvatar textured-mesh renderer."""

from __future__ import annotations

from emma.external.gaussian_avatar import gaussian_avatar_module


LOCAL_RENDERER_SHA256 = (
    "e9b18250b382f01d392ed91b38fbb484c20c872c901f4769570a3a39d2b361e3"
)

_renderer = gaussian_avatar_module(
    "local_renderer", sha256=LOCAL_RENDERER_SHA256
)

preload_cached_nvdiffrast_plugin = _renderer.preload_cached_nvdiffrast_plugin
scale_img_nhwc = _renderer.scale_img_nhwc
safe_normalize = _renderer.safe_normalize
Renderer = _renderer.Renderer


__all__ = [
    "LOCAL_RENDERER_SHA256",
    "Renderer",
    "preload_cached_nvdiffrast_plugin",
    "safe_normalize",
    "scale_img_nhwc",
]
