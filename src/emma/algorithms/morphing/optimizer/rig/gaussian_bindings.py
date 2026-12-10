"""FLAME and mesh primitives from the pinned GaussianAvatar implementation."""

from emma.external.gaussian_avatar import gaussian_avatar_module


_graphics = gaussian_avatar_module(
    "utils.graphics_utils",
    sha256="e508506c5ef0e3eb996fb4b75bfe9a4dac06ae7597dc2e9958534609db0e23d1",
)
compute_face_orientation = _graphics.compute_face_orientation

_model = gaussian_avatar_module(
    "scene.flame_gaussian_model",
    sha256="6a0added1af840b3fd244301fcea1f1425df104e47c197fbf53e2a18399afcd4",
).FlameGaussianModel
get_base_static_offset = _model.get_base_static_offset
get_delta_static_offset = _model.get_delta_static_offset
get_total_static_offset = _model.get_total_static_offset
update_mesh_properties = _model.update_mesh_properties
select_mesh_by_timestep = _model.select_mesh_by_timestep

_lbs = gaussian_avatar_module(
    "flame_model.lbs",
    sha256="132c9266bd79d7c68a39e225910ca251bcb9664ae3a8409eb5454b0b9c02afb8",
)
blend_shapes = _lbs.blend_shapes
vertices2joints = _lbs.vertices2joints
