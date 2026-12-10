"""Source files that can affect native optimization outputs."""

from __future__ import annotations

from pathlib import Path

from emma.algorithms import first_surface
from emma.algorithms import first_surface_artifacts
from emma.algorithms import first_surface_contract
from emma.algorithms import first_surface_invariants
from emma.algorithms import first_surface_optimization
from emma.algorithms import first_surface_views
from emma.algorithms import flame_pose_cache
from emma.algorithms import parent_selector
from emma.algorithms import preblend as native_preblend
from emma.algorithms import parent_selector as native_parent_selector
from emma.algorithms import child_birth as native_child_birth
from emma.algorithms import no_adaptive_subdivision as native_no_adaptive_subdivision
from emma.algorithms import no_editability_maps as native_no_editability_maps
from emma.algorithms import hair_normal_snap as native_hair_normal_snap
from emma.algorithms import hair_routes as native_hair_routes
from emma.algorithms import route_controls as native_route_controls
from emma.algorithms import route_materializer as native_route_materializer
from emma.algorithms import routecore_artifacts as native_routecore_artifacts
from emma.algorithms import routecore_process as native_routecore_process
from emma.algorithms import routecore_stages as native_routecore_stages
from emma.algorithms import scale_routes as native_scale_routes
from emma.algorithms import sh0_finish as native_sh0_finish
from emma.algorithms import flame_pose_cache as native_flame_pose_cache
from emma.algorithms import surface_subdivision as native_surface_subdivision
from emma.algorithms import topology_lineage as native_topology_lineage
from emma.algorithms.routecore_artifacts import active_routecore_sources
from emma.algorithms import routecore_backend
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
            Path(routecore_backend.__file__).resolve(),
            Path(release.__file__).resolve(),
            release.PAPER_SEAL.resolve(),
            release.RELEASE_SEAL.resolve(),
            Path(__file__).resolve(),
        },
        key=lambda path: path.as_posix(),
    )
)


__all__ = [
    "FIRST_SURFACE_IMPLEMENTATION_MODULES",
    "ROUTECORE_IMPLEMENTATION_FILES",
    "native_child_birth",
    "native_flame_pose_cache",
    "native_hair_normal_snap",
    "native_hair_routes",
    "native_no_adaptive_subdivision",
    "native_no_editability_maps",
    "native_parent_selector",
    "native_preblend",
    "native_route_controls",
    "native_route_materializer",
    "native_routecore_artifacts",
    "native_routecore_process",
    "native_routecore_stages",
    "native_scale_routes",
    "native_sh0_finish",
    "native_surface_subdivision",
    "native_topology_lineage",
]
