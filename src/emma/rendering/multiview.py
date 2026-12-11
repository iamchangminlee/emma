"""Load a FLAME-bound Gaussian checkpoint with its calibrated neutral views."""

from argparse import Namespace
from types import SimpleNamespace


def camera_options(arguments: Namespace):
    """Use the same crop and motion convention in every geometry and appearance pass."""
    output_dir = arguments.output_dir
    return SimpleNamespace(
        checkpoint=str(arguments.checkpoint),
        source_path=arguments.source_path,
        out_dir=str(output_dir),
        vhap_param=arguments.vhap_param,
        vhap_template_mesh="",
        flame_motion_source_dir="",
        flame_motion_fields="",
        ga_mv_camera_ids=arguments.camera_ids,
        ga_mv_timestep=arguments.ga_timestep,
        ga_mv_front_camera_ids=(
            "" if arguments.front_camera_json else str(arguments.front_id)
        ),
        ga_mv_front_gt_path=arguments.front_image,
        ga_mv_extra_front_camera_json=arguments.front_camera_json,
        ga_mv_front_motion_npz=arguments.front_motion_npz,
        ga_mv_front_motion_fields=arguments.front_motion_fields,
        ga_mv_side_motion_npz=arguments.side_motion_npz,
        ga_mv_side_motion_fields=arguments.side_motion_fields,
        white_background=True,
    )


def load_views(arguments: Namespace):
    from optimization_full_gs_confidence_canonical_mvc import build_ga_scene_multiview_items

    from emma.rendering.model import load_gaussian_model

    options = camera_options(arguments)
    gaussians, scene = load_gaussian_model(options)
    gaussians.select_mesh_by_timestep(arguments.ga_timestep)
    items, timestep = build_ga_scene_multiview_items(scene, options)
    if len(items) != arguments.expected_view_count:
        raise ValueError(f"expected {arguments.expected_view_count} views, found {len(items)}")
    return gaussians, items, timestep
