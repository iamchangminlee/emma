"""Thin bindings to pinned GaussianAvatar face-orientation primitives."""

from __future__ import annotations

from emma.external.gaussian_avatar import gaussian_avatar_module


GRAPHICS_UTILS_SHA256 = (
    "e508506c5ef0e3eb996fb4b75bfe9a4dac06ae7597dc2e9958534609db0e23d1"
)
_graphics = gaussian_avatar_module(
    "utils.graphics_utils", sha256=GRAPHICS_UTILS_SHA256
)

dot = _graphics.dot
length = _graphics.length
safe_normalize = _graphics.safe_normalize
compute_face_orientation = _graphics.compute_face_orientation


__all__ = [
    "GRAPHICS_UTILS_SHA256",
    "dot",
    "length",
    "safe_normalize",
    "compute_face_orientation",
]
