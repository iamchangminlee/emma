"""Canonical target-geometry startup dispatch for RouteCore optimization."""

from __future__ import annotations

from typing import Any


# Production binds these to the exact detached dependency objects after the
# historical optimizer module has loaded. Qualification supplies isolated
# fakes. Keeping dependencies explicit prevents a broad optimizer import here.
replace_flame_shape_static_from_npz: Any = None
apply_external_flame_motion_fields: Any = None
keep_only_selected_source_flame_motion_fields: Any = None
replace_flame_template_with_obj: Any = None


def apply_canonical_geometry_to_gaussians(gaussians, dataset, args):
    """Apply the target character mesh convention before optimization starts."""
    if not dataset.bind_to_mesh:
        return

    if bool(getattr(args, "retain_source_supporting_mesh", False)):
        if args.flame_motion_source_dir:
            apply_external_flame_motion_fields(
                gaussians,
                args.flame_motion_source_dir,
                args.flame_motion_fields,
            )
        print("[SOURCE_MESH_RETAINED] kept checkpoint template, shape, static offsets, and Gaussian supporting frames")
        return

    if args.vhap_canonical_flame_param:
        replace_flame_shape_static_from_npz(gaussians, args.vhap_canonical_flame_param)
        if args.flame_motion_source_dir:
            apply_external_flame_motion_fields(
                gaussians,
                args.flame_motion_source_dir,
                args.flame_motion_fields,
            )
        elif args.flame_motion_fields:
            keep_only_selected_source_flame_motion_fields(
                gaussians,
                args.vhap_canonical_flame_param,
                args.flame_motion_fields,
            )
        return

    if args.vhap_template_mesh:
        replace_flame_template_with_obj(
            gaussians,
            args.vhap_template_mesh,
            zero_shape_and_static_offset=args.vhap_template_zero_shape_static,
            zero_motion=args.vhap_template_zero_motion,
        )
        if args.flame_motion_source_dir:
            apply_external_flame_motion_fields(
                gaussians,
                args.flame_motion_source_dir,
                args.flame_motion_fields,
            )
        elif args.flame_motion_fields:
            keep_only_selected_source_flame_motion_fields(
                gaussians,
                args.vhap_canonical_flame_param,
                args.flame_motion_fields,
            )


__all__ = ["apply_canonical_geometry_to_gaussians"]
