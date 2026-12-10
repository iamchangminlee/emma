"""Native RouteCore Gaussian-model creation dispatch."""

from __future__ import annotations


def create_avatar_gaussians(dataset):
    """Create the Gaussian model variant requested by the dataset config."""
    if dataset.bind_to_mesh:
        return FlameGaussianModel(
            dataset.sh_degree,
            dataset.disable_flame_static_offset,
            dataset.not_finetune_flame_params,
        )
    return GaussianModel(dataset.sh_degree)


__all__ = ["create_avatar_gaussians"]
