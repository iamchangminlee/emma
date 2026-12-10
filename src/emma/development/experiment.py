"""Typed, isolated parameter patches for rebuttal experiments.

This module deliberately does not alter the canonical Full-v11 singleton.
An experiment patch produces a new recipe identity and can be resolved by
scientific subprocesses only while its exact source path is explicitly bound
through ``EMMS_EXPERIMENT_PATCH``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass, replace
import json
import os
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Iterator, Mapping

from emma.optimization.paper_recipe import FULL_V11_RECIPE, FullV11Recipe
from emma.paths import EMMS_SOURCE_ROOT
from emma.runtime.profile import fingerprint


EXPERIMENT_PATCH_ENV = "EMMS_EXPERIMENT_PATCH"
EXPERIMENT_PATCH_KIND = "emms.rebuttal-experiment-patch"
EXPERIMENT_PATCH_SCHEMA_VERSION = 1
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9._-]{0,63}$")
_MAX_PATCH_BYTES = 256 * 1024


class ExperimentPatchError(RuntimeError):
    """Raised when a development patch is ambiguous, unsafe, or unsupported."""


_TOP_LEVEL_FIELDS = {
    "preblend": "target_mesh_refinement",
    "preblend_transport_floor": "target_mesh_refinement",
    "preblend_src_pres_max": "target_mesh_refinement",
    "sh0_feature_lr": "appearance_and_surface_objectives",
}
_PREFIX_COMPONENTS = {
    "routecore": "appearance_and_surface_objectives",
    "selector": "adaptive_subdivision",
    "variable_children": "adaptive_subdivision",
    "hair_to_skin": "appearance_and_surface_objectives",
    "first_surface": "appearance_and_surface_objectives",
}
_BLOCKED_FIELDS = frozenset(
    {
        # These values shape checkpoint/output names that remain frozen in the
        # accepted Full-v11 graph. Exposing them would create misleading plans.
        "variable_children.checkpoint_iteration",
        "hair_to_skin.appearance_iterations",
        "hair_to_skin.surface_iterations",
        "first_surface.phase_a_epochs",
        "first_surface.phase_b_epochs",
    }
)


def _editable_fields() -> dict[str, str]:
    editable = dict(_TOP_LEVEL_FIELDS)
    for prefix, component in _PREFIX_COMPONENTS.items():
        value = getattr(FULL_V11_RECIPE, prefix)
        for item in fields(value):
            dotted = f"{prefix}.{item.name}"
            if dotted not in _BLOCKED_FIELDS:
                editable[dotted] = component
    return editable


EDITABLE_RECIPE_FIELDS: Mapping[str, str] = MappingProxyType(_editable_fields())


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _safe_patch_path(path: str | Path) -> Path:
    resolved = Path(path).resolve(strict=True)
    if not resolved.is_file() or resolved.is_symlink():
        raise ExperimentPatchError(f"experiment patch is not a safe file: {resolved}")
    if not _is_relative_to(resolved, EMMS_SOURCE_ROOT):
        raise ExperimentPatchError(
            f"experiment patch must be checked in below {EMMS_SOURCE_ROOT}: {resolved}"
        )
    if resolved.stat().st_size > _MAX_PATCH_BYTES:
        raise ExperimentPatchError(f"experiment patch is too large: {resolved}")
    return resolved


def _strict_value(value: Any, expected: Any, *, field_path: str) -> Any:
    if isinstance(expected, bool):
        if not isinstance(value, bool):
            raise ExperimentPatchError(f"{field_path} must be boolean")
        return value
    if isinstance(expected, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ExperimentPatchError(f"{field_path} must be an integer")
        return value
    if isinstance(expected, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ExperimentPatchError(f"{field_path} must be numeric")
        value = float(value)
        if not (-1.0e300 < value < 1.0e300):
            raise ExperimentPatchError(f"{field_path} must be finite")
        return value
    if isinstance(expected, str):
        if not isinstance(value, str):
            raise ExperimentPatchError(f"{field_path} must be a string")
        return value
    if isinstance(expected, tuple):
        if not isinstance(value, (list, tuple)) or not value:
            raise ExperimentPatchError(f"{field_path} must be a non-empty array")
        if not expected:
            return tuple(value)
        return tuple(
            _strict_value(item, expected[0], field_path=f"{field_path}[{index}]")
            for index, item in enumerate(value)
        )
    raise ExperimentPatchError(
        f"{field_path} has unsupported recipe type {type(expected).__name__}"
    )


def _value_at(recipe: FullV11Recipe, dotted: str) -> Any:
    value: Any = recipe
    for part in dotted.split("."):
        value = getattr(value, part)
    return value


def _replace_at(recipe: FullV11Recipe, dotted: str, value: Any) -> FullV11Recipe:
    parts = dotted.split(".")
    if len(parts) == 1:
        return replace(recipe, **{parts[0]: value})
    owner = getattr(recipe, parts[0])
    if not is_dataclass(owner) or len(parts) != 2:
        raise ExperimentPatchError(f"unsupported nested recipe path: {dotted}")
    return replace(recipe, **{parts[0]: replace(owner, **{parts[1]: value})})


@dataclass(frozen=True)
class ExperimentPatch:
    """One checked-in, result-affecting change set derived from Full-v11."""

    path: Path
    experiment_id: str
    description: str
    changes: Mapping[str, Any]
    patch_sha256: str

    @property
    def recipe_id(self) -> str:
        return f"emms_dev_{self.experiment_id}_{self.patch_sha256[:12]}"

    @property
    def affected_components(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(EDITABLE_RECIPE_FIELDS[path] for path in self.changes)
        )

    def apply(self, base: FullV11Recipe = FULL_V11_RECIPE) -> FullV11Recipe:
        if (
            base.recipe_id != FULL_V11_RECIPE.recipe_id
            or base.fingerprint != FULL_V11_RECIPE.fingerprint
        ):
            raise ExperimentPatchError("experiment patch requires canonical Full-v11")
        recipe = base
        for dotted, raw in self.changes.items():
            expected = _value_at(recipe, dotted)
            value = _strict_value(raw, expected, field_path=dotted)
            if value == expected:
                raise ExperimentPatchError(f"experiment change is a no-op: {dotted}")
            recipe = _replace_at(recipe, dotted, value)
        return replace(recipe, recipe_id=self.recipe_id)

    def diff(self) -> tuple[dict[str, Any], ...]:
        resolved = self.apply()
        return tuple(
            {
                "field": dotted,
                "component": EDITABLE_RECIPE_FIELDS[dotted],
                "before": _value_at(FULL_V11_RECIPE, dotted),
                "after": _value_at(resolved, dotted),
            }
            for dotted in self.changes
        )

    def to_dict(self) -> dict[str, Any]:
        recipe = self.apply()
        return {
            "schema_version": EXPERIMENT_PATCH_SCHEMA_VERSION,
            "kind": EXPERIMENT_PATCH_KIND,
            "experiment_id": self.experiment_id,
            "description": self.description,
            "path": str(self.path),
            "patch_sha256": self.patch_sha256,
            "parent_recipe_id": FULL_V11_RECIPE.recipe_id,
            "parent_recipe_fingerprint": FULL_V11_RECIPE.fingerprint,
            "recipe_id": recipe.recipe_id,
            "recipe_fingerprint": recipe.fingerprint,
            "affected_components": list(self.affected_components),
            "changes": list(self.diff()),
            "canonical_full_v11": False,
        }


def load_experiment_patch(path: str | Path) -> ExperimentPatch:
    resolved = _safe_patch_path(path)
    try:
        document = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ExperimentPatchError(f"invalid experiment JSON: {resolved}") from error
    if not isinstance(document, dict) or set(document) != {
        "schema_version",
        "kind",
        "experiment_id",
        "base_recipe_id",
        "description",
        "changes",
    }:
        raise ExperimentPatchError("experiment patch has unknown or missing fields")
    if (
        document["schema_version"] != EXPERIMENT_PATCH_SCHEMA_VERSION
        or document["kind"] != EXPERIMENT_PATCH_KIND
        or document["base_recipe_id"] != FULL_V11_RECIPE.recipe_id
    ):
        raise ExperimentPatchError("experiment patch schema or base recipe mismatch")
    experiment_id = document["experiment_id"]
    if not isinstance(experiment_id, str) or not _IDENTIFIER.fullmatch(experiment_id):
        raise ExperimentPatchError(
            "experiment_id must be a short lowercase path-safe identifier"
        )
    description = document["description"]
    if not isinstance(description, str) or not description.strip():
        raise ExperimentPatchError("experiment description must be non-empty")
    changes = document["changes"]
    if not isinstance(changes, dict) or not changes:
        raise ExperimentPatchError("experiment changes must be a non-empty object")
    unknown = sorted(set(changes) - set(EDITABLE_RECIPE_FIELDS))
    if unknown:
        raise ExperimentPatchError(
            "unsupported experiment recipe fields: " + ", ".join(unknown)
        )
    patch = ExperimentPatch(
        path=resolved,
        experiment_id=experiment_id,
        description=description.strip(),
        changes=MappingProxyType(dict(changes)),
        patch_sha256=fingerprint(document),
    )
    patch.apply()
    return patch


def active_experiment_patch() -> ExperimentPatch | None:
    value = os.environ.get(EXPERIMENT_PATCH_ENV)
    return load_experiment_patch(value) if value else None


def resolve_active_experiment_recipe(recipe_id: str) -> FullV11Recipe | None:
    patch = active_experiment_patch()
    if patch is None:
        return None
    recipe = patch.apply()
    if recipe.recipe_id != recipe_id:
        raise ExperimentPatchError(
            f"active experiment resolves {recipe.recipe_id!r}, not {recipe_id!r}"
        )
    return recipe


def experiment_environment_bindings(recipe_id: str) -> dict[str, str]:
    """Propagate an authenticated patch only for its derived recipe."""

    patch = active_experiment_patch()
    if patch is None:
        return {}
    if patch.recipe_id != recipe_id:
        raise ExperimentPatchError(
            f"active patch does not authorize recipe {recipe_id!r}"
        )
    return {EXPERIMENT_PATCH_ENV: str(patch.path)}


@contextmanager
def activate_experiment_patch(path: str | Path) -> Iterator[ExperimentPatch]:
    """Bind one patch for this process and all explicitly built child envs."""

    patch = load_experiment_patch(path)
    previous = os.environ.get(EXPERIMENT_PATCH_ENV)
    os.environ[EXPERIMENT_PATCH_ENV] = str(patch.path)
    try:
        yield patch
    finally:
        if previous is None:
            os.environ.pop(EXPERIMENT_PATCH_ENV, None)
        else:
            os.environ[EXPERIMENT_PATCH_ENV] = previous


__all__ = [
    "EDITABLE_RECIPE_FIELDS",
    "EXPERIMENT_PATCH_ENV",
    "ExperimentPatch",
    "ExperimentPatchError",
    "activate_experiment_patch",
    "active_experiment_patch",
    "experiment_environment_bindings",
    "load_experiment_patch",
    "resolve_active_experiment_recipe",
]
