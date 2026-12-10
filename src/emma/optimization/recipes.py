"""Select the paper configuration or one of its five ablations.

All result-affecting Full-v11 constants live in :mod:`emma.optimization.paper_recipe`.
This module only gives the five paper ablations stable identities, applies their
single documented change, and records which evaluation each one requires.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from emma.optimization.paper_recipe import FULL_V11_RECIPE, FullV11Recipe


FULL_RECIPE_ID = FULL_V11_RECIPE.recipe_id
NO_GRADIENT_MODULATION_RECIPE_ID = "emms_gpt_no_gradient_modulation_v11"
NO_ANIM_LOSS_RECIPE_ID = "emms_gpt_no_anim_loss_v11"
NO_ADAPTIVE_SUBDIVISION_RECIPE_ID = "emms_gpt_no_adaptive_subdivision_v11"
NO_EDITABILITY_MAPS_RECIPE_ID = "emms_gpt_no_editability_maps_v11"
SOURCE_MESH_RETAINED_RECIPE_ID = "emms_gpt_source_mesh_retained_v11"


class ExecutionRecipeError(RuntimeError):
    """Raised when a requested scientific recipe is not explicitly supported."""


@dataclass(frozen=True)
class OfficialAblation:
    """Execution identity and paper evaluation for one fixed ablation."""

    recipe_id: str
    evaluation_scope: str
    compute_gcd: bool
    compute_coverage: bool
    paired_full_warmup: bool = False


OFFICIAL_ABLATIONS: Mapping[str, OfficialAblation] = MappingProxyType(
    {
        "no_gradient_modulation": OfficialAblation(
            recipe_id=NO_GRADIENT_MODULATION_RECIPE_ID,
            evaluation_scope="neutral",
            compute_gcd=True,
            compute_coverage=False,
        ),
        "no_anim_loss": OfficialAblation(
            recipe_id=NO_ANIM_LOSS_RECIPE_ID,
            evaluation_scope="animation",
            compute_gcd=False,
            compute_coverage=True,
        ),
        "no_adaptive_subdivision": OfficialAblation(
            recipe_id=NO_ADAPTIVE_SUBDIVISION_RECIPE_ID,
            evaluation_scope="neutral",
            compute_gcd=True,
            compute_coverage=False,
            paired_full_warmup=True,
        ),
        "no_editability_maps": OfficialAblation(
            recipe_id=NO_EDITABILITY_MAPS_RECIPE_ID,
            evaluation_scope="neutral",
            compute_gcd=True,
            compute_coverage=False,
        ),
        "source_mesh_retained": OfficialAblation(
            recipe_id=SOURCE_MESH_RETAINED_RECIPE_ID,
            evaluation_scope="neutral",
            compute_gcd=True,
            compute_coverage=False,
        ),
    }
)
_OFFICIAL_ABLATION_BY_RECIPE_ID = MappingProxyType(
    {definition.recipe_id: name for name, definition in OFFICIAL_ABLATIONS.items()}
)


def resolve_execution_recipe(recipe_id: str = FULL_RECIPE_ID) -> FullV11Recipe:
    """Return one immutable, closed scientific recipe.

    Full returns the approved singleton. Each ablation starts from that exact
    singleton and changes only the mechanism named by its identifier.
    """

    if recipe_id == FULL_RECIPE_ID:
        return FULL_V11_RECIPE
    if recipe_id == NO_GRADIENT_MODULATION_RECIPE_ID:
        return replace(
            FULL_V11_RECIPE,
            recipe_id=recipe_id,
            ablation="no_gradient_modulation",
        )
    if recipe_id == NO_ANIM_LOSS_RECIPE_ID:
        return replace(
            FULL_V11_RECIPE,
            recipe_id=recipe_id,
            ablation="no_anim_loss",
            routecore=replace(
                FULL_V11_RECIPE.routecore,
                distribution_mode="none",
                kinematic_mode="none",
            ),
        )
    if recipe_id == NO_ADAPTIVE_SUBDIVISION_RECIPE_ID:
        return replace(
            FULL_V11_RECIPE,
            recipe_id=recipe_id,
            ablation="no_adaptive_subdivision",
        )
    if recipe_id == NO_EDITABILITY_MAPS_RECIPE_ID:
        return replace(
            FULL_V11_RECIPE,
            recipe_id=recipe_id,
            ablation="no_editability_maps",
        )
    if recipe_id == SOURCE_MESH_RETAINED_RECIPE_ID:
        return replace(
            FULL_V11_RECIPE,
            recipe_id=recipe_id,
            ablation="source_mesh_retained",
            preblend=0.0,
        )

    # Development recipes are intentionally absent from the global registry.
    # An exact checked-in patch must be explicitly active in this process.
    try:
        from emma.development.experiment import (
            ExperimentPatchError,
            resolve_active_experiment_recipe,
        )

        experiment = resolve_active_experiment_recipe(recipe_id)
    except ExperimentPatchError as error:
        raise ExecutionRecipeError(str(error)) from error
    if experiment is not None:
        return experiment
    raise ExecutionRecipeError(f"unsupported executable recipe: {recipe_id!r}")


def recipe_contract_path(recipe: FullV11Recipe) -> Path:
    """Return the source file that defines the requested recipe."""

    if recipe.recipe_id == FULL_RECIPE_ID:
        return Path(__file__).with_name("paper_recipe.py")
    if recipe.recipe_id.startswith("emms_dev_"):
        try:
            from emma.development.experiment import active_experiment_patch

            patch = active_experiment_patch()
        except Exception as error:  # fail closed at the contract boundary
            raise ExecutionRecipeError(
                f"cannot authenticate experiment recipe {recipe.recipe_id!r}"
            ) from error
        if patch is None or patch.recipe_id != recipe.recipe_id:
            raise ExecutionRecipeError(
                f"experiment recipe has no active patch: {recipe.recipe_id!r}"
            )
        return patch.path
    if recipe.recipe_id not in _OFFICIAL_ABLATION_BY_RECIPE_ID:
        raise ExecutionRecipeError(
            f"recipe has no checked-in execution source: {recipe.recipe_id!r}"
        )
    return Path(__file__)


def execution_cache_run_id(run_id: str, recipe_id: str) -> str:
    """Keep Full cache paths stable and isolate every non-Full recipe."""

    return run_id if recipe_id == FULL_RECIPE_ID else f"{run_id}--{recipe_id}"


__all__ = [
    "ExecutionRecipeError",
    "FULL_RECIPE_ID",
    "NO_GRADIENT_MODULATION_RECIPE_ID",
    "NO_ANIM_LOSS_RECIPE_ID",
    "NO_ADAPTIVE_SUBDIVISION_RECIPE_ID",
    "NO_EDITABILITY_MAPS_RECIPE_ID",
    "SOURCE_MESH_RETAINED_RECIPE_ID",
    "OFFICIAL_ABLATIONS",
    "OfficialAblation",
    "execution_cache_run_id",
    "recipe_contract_path",
    "resolve_execution_recipe",
]
