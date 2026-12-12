"""Loss weights, trainable attributes and learning rates for the four fitting passes."""

from emma.optimization.settings import PAPER_SETTINGS


def fitting_settings(stage, inputs, initial, model_dir, iterations, routes):
    """Build one launch directly from the calibrated inputs and the pass schedule."""
    camera = PAPER_SETTINGS.camera
    settings = dict(
        source_path=str(inputs.source_scene),
        model_path=str(model_dir),
        checkpoint=str(initial),
        white_background=True,
        eval=True,
        bind_to_mesh=True,
        different_data=True,
        quiet=True,
        target_param=str(inputs.target_param),
        textured_mesh_obj=str(inputs.target_obj),
        front_camera_json=str(inputs.front_camera),
        front_image=str(inputs.target_front),
        front_motion_npz=str(inputs.neutral_motion),
        side_motion_npz=str(inputs.side_motion),
        camera_ids=camera.camera_ids,
        ga_timestep=camera.ga_timestep,
        motion_fields=camera.motion_fields,
        expected_view_count=camera.view_count,
        skip_animation=True,
        stage=stage,
        fit_iterations=iterations,
        routes={name: str(path) for name, path in routes.items()},
        lambda_dssim=0.2,
        use_support_splat_nan_guard=False,
        freeze_gs_opacity=stage in ("warmup", "joint"),
        freeze_gs_spatial=stage == "hair-appearance",
        freeze_gs_xyz=stage == "hair-surface",
        gaussian_route_src_pres_hard_threshold=0.5,
        canonical_mvc_front_photo_weight=3.4,
        canonical_mvc_mesh_sil_weight=1.0,
        canonical_mvc_mesh_edge_weight=0.12,
        canonical_mvc_mesh_outside_weight=1.0,
        canonical_mvc_mesh_rgb_gradient_weight=0.2,
    )
    if stage in ("warmup", "joint"):
        settings.update(morphing_settings(inputs))
    else:
        settings.update(hair_settings(stage))
    return settings


def morphing_settings(inputs):
    """Warmup and joint fit geometry and SH0, with source priors on the original topology."""
    return dict(
        gaussian_route_geo_floor=0.15,
        gaussian_route_app_floor=0.10,
        gaussian_route_opacity_floor=0.25,
        disconnected_opacity_interval=25,
        disconnected_opacity_start=150,
        disconnected_opacity_cap=0.001,
        disconnected_alpha_threshold=0.02,
        disconnected_layers=10,
        disconnected_min_weight=0.001,
        disconnected_mesh_threshold=0.5,
        disconnected_mass_floor=0.05,
        disconnected_preservation_max=0.25,
        canonical_mvc_mesh_rgb_weight=0.8,
        canonical_mvc_mesh_rgb_features_only=True,
        canonical_mvc_source_alpha_floor_weight=0.08,
        canonical_mvc_source_alpha_floor=0.96,
        canonical_mvc_source_alpha_floor_threshold=0.04,
        canonical_mvc_source_alpha_floor_softness=0.12,
        source_checkpoint=str(inputs.checkpoint),
        human_distribution_prior_dir=str(inputs.distribution_prior_dir),
        human_distribution_color_dev_weight=0.012,
        human_distribution_color_dev_ratio=1.2,
        human_distribution_color_dev_margin=0.05,
        human_distribution_residual_moment_weight=0.01,
        human_distribution_xyz_residual_weight=0.05,
        human_distribution_xyz_residual_margin=0.020,
        human_distribution_opacity_edit_suppress=1.0,
        human_distribution_moment_edit_suppress=1.0,
        human_distribution_opacity_floor_weight=0.04,
        human_distribution_opacity_floor_ratio=0.9,
        human_distribution_opacity_floor_margin=0.015,
        human_distribution_opacity_source_threshold=0.15,
        human_distribution_opacity_moment_weight=0.01,
        human_distribution_scale_cap_weight=0.05,
        human_distribution_scale_cap_ratio=1.2,
        human_distribution_scale_cap_margin=0.015,
        human_distribution_scale_axis_cap_weight=0.08,
        human_distribution_scale_axis_cap_ratio=1.35,
        human_distribution_scale_axis_cap_margin=0.02,
        human_distribution_scale_moment_weight=0.01,
        source_anchor_lambda_xyz=0.02,
        source_anchor_lambda_rotation=0.008,
        source_anchor_xyz_threshold=0.2,
        source_anchor_rotation_threshold=0.15,
        source_anchor_edit_floor=0.1,
        source_anchor_edit_ceil=0.8,
        source_anchor_min_preserve=0.03,
        source_anchor_geo_min_preserve=0.03,
    )


def hair_settings(stage):
    """Optimize only the exposed skin identified by the hair-to-skin mask."""
    hair = PAPER_SETTINGS.hair_to_skin
    settings = dict(
        gaussian_route_geo_floor=0.0,
        gaussian_route_app_floor=0.0,
        gaussian_route_opacity_floor=0.0,
        canonical_mvc_source_alpha_floor_weight=0.0,
        canonical_mvc_mesh_rgb_weight=1.0,
        canonical_mvc_mesh_rgb_features_only=False,
        disconnected_opacity_interval=0,
    )
    if stage == "hair-surface":
        settings.update(
            feature_lr=hair.surface_feature_lr,
            opacity_lr=hair.surface_opacity_lr,
            scaling_lr=hair.surface_scaling_lr,
            rotation_lr=hair.surface_rotation_lr,
        )
    elif stage == "hair-appearance":
        settings.update(
            feature_lr=hair.appearance_feature_lr,
            opacity_lr=hair.appearance_opacity_lr,
        )
    else:
        raise ValueError(f"unknown fitting stage: {stage}")
    return settings
