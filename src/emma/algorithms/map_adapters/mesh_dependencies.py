"""Install shared EMMS functions in the mesh-render boundary."""

from __future__ import annotations

import inspect
from types import ModuleType

from emma.algorithms import canonical_mvc_textured_mesh_loader as mesh_loader
from emma.algorithms import canonical_mvc_textured_mesh_render as mesh_render
from emma.algorithms import routecore_checkpoint as checkpoint
from emma.algorithms import routecore_rgb_tensor_loader as rgb_loader
from emma.evaluation import flame_template


class MapMeshDependencyReuseError(RuntimeError):
    """Raised when a mesh dependency cannot be installed exactly."""


def install_mesh_dependencies(detached: ModuleType) -> None:
    checkpoint_globals = detached.load_checkpoint.__globals__
    checkpoint.torch = checkpoint_globals["torch"]

    rgb_globals = detached.load_rgb_tensor_resized.__globals__
    rgb_loader.Image = rgb_globals["Image"]
    rgb_loader.ToTensor = rgb_globals["ToTensor"]

    template_globals = inspect.unwrap(
        detached.replace_flame_template_with_obj
    ).__globals__
    flame_template.os = template_globals["os"]
    flame_template.torch = template_globals["torch"]

    loader_globals = detached.canonical_mvc_load_textured_obj.__globals__
    for name in ("Path", "np", "Image", "torch", "F"):
        setattr(mesh_loader, name, loader_globals[name])
    loader_function = mesh_loader.canonical_mvc_load_textured_obj
    for name, expected in (
        ("canonical_mvc_parse_obj_face_token", mesh_loader.canonical_mvc_parse_obj_face_token),
        ("canonical_mvc_load_mtl_texture", mesh_loader.canonical_mvc_load_mtl_texture),
        ("CanonicalMVCTexturedMesh", mesh_loader.CanonicalMVCTexturedMesh),
    ):
        if loader_function.__globals__[name] is not expected:
            raise MapMeshDependencyReuseError(
                f"textured-mesh loader dependency mismatch: {name}"
            )

    render_globals = inspect.unwrap(
        detached.canonical_mvc_render_textured_mesh
    ).__globals__
    for name in ("json", "np", "torch", "F"):
        setattr(mesh_render, name, render_globals[name])
    if (
        inspect.unwrap(mesh_render.canonical_mvc_render_textured_mesh)
        .__globals__["CanonicalMVCTexturedMesh"]
        is not mesh_loader.CanonicalMVCTexturedMesh
    ):
        raise MapMeshDependencyReuseError("textured-render mesh class mismatch")

    replacements = {
        "load_checkpoint": checkpoint.load_checkpoint,
        "load_rgb_tensor_resized": rgb_loader.load_rgb_tensor_resized,
        "replace_flame_template_with_obj": flame_template.replace_flame_template_with_obj,
        "canonical_mvc_load_textured_obj": mesh_loader.canonical_mvc_load_textured_obj,
        "canonical_mvc_render_textured_mesh": mesh_render.canonical_mvc_render_textured_mesh,
    }
    for name, function in replacements.items():
        setattr(detached, name, function)
        if getattr(detached, name) is not function:
            raise MapMeshDependencyReuseError(
                f"mesh dependency function mismatch: {name}"
            )
__all__ = [
    "MapMeshDependencyReuseError",
    "install_mesh_dependencies",
]
