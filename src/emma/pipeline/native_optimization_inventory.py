"""Source files that can affect native optimization outputs."""

from __future__ import annotations

from pathlib import Path

from emma.algorithms.morphing.surface import refine as first_surface
from emma.algorithms.morphing.surface import artifacts as first_surface_artifacts
from emma.algorithms.morphing.surface import inputs as first_surface_contract
from emma.algorithms.morphing.surface import invariants as first_surface_invariants
from emma.algorithms.morphing.surface import optimization as first_surface_optimization
from emma.algorithms.morphing.surface import views as first_surface_views
from emma.algorithms.morphing.surface import pose_cache as flame_pose_cache
from emma.algorithms.morphing.subdivision import select_parents as parent_selector
from emma.algorithms.morphing.optimizer.artifacts import active_routecore_sources
from emma.runtime import release


FIRST_SURFACE_IMPLEMENTATION_MODULES = (
    first_surface,
    first_surface_artifacts,
    first_surface_contract,
    first_surface_invariants,
    first_surface_optimization,
    first_surface_views,
    flame_pose_cache,
    parent_selector,
)

ROUTECORE_IMPLEMENTATION_FILES = tuple(
    sorted(
        {
            *active_routecore_sources(),
            Path(release.__file__).resolve(),
            release.PAPER_SEAL.resolve(),
            release.RELEASE_SEAL.resolve(),
            Path(__file__).resolve(),
        },
        key=lambda path: path.as_posix(),
    )
)
