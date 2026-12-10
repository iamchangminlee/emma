"""Typed storage roots, kept outside the scientific recipe fingerprint."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from emma.case import Case
from emma.contracts.serialization import ContractValidationError, validate_identifier
from emma.paths import EMMS_DATA_ROOT


PRODUCTION_DATA_ROOT = EMMS_DATA_ROOT
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _resolved_absolute(value: str | Path, *, field: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise ContractValidationError(f"{field} must be absolute")
    return path.resolve(strict=False)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class StoragePaths:
    """Operational roots. None of these paths is a scientific recipe field."""

    inputs_root: Path
    results_root: Path
    caches_root: Path
    equivalence_root: Path
    staging_root: Path
    runtime_root: Path
    allowed_root: Path = PRODUCTION_DATA_ROOT

    def __post_init__(self) -> None:
        allowed = _resolved_absolute(self.allowed_root, field="allowed_root")
        object.__setattr__(self, "allowed_root", allowed)
        names = (
            "inputs_root",
            "results_root",
            "caches_root",
            "equivalence_root",
            "staging_root",
            "runtime_root",
        )
        resolved: list[Path] = []
        for name in names:
            path = _resolved_absolute(getattr(self, name), field=name)
            if not _is_relative_to(path, allowed) or path == allowed:
                raise ContractValidationError(f"{name} must be a child of {allowed}")
            object.__setattr__(self, name, path)
            resolved.append(path)
        if len(resolved) != len(set(resolved)):
            raise ContractValidationError("StoragePaths roots must be distinct")
        for index, first in enumerate(resolved):
            for second in resolved[index + 1 :]:
                if _is_relative_to(first, second) or _is_relative_to(second, first):
                    raise ContractValidationError("StoragePaths roots must not overlap")

    @classmethod
    def production(cls, root: str | Path = PRODUCTION_DATA_ROOT) -> "StoragePaths":
        root = Path(root).resolve(strict=False)
        return cls(
            allowed_root=root,
            inputs_root=root / "inputs",
            results_root=root / "results",
            caches_root=root / "caches",
            equivalence_root=root / "equivalence",
            staging_root=root / "staging",
            runtime_root=root / "runtime",
        )

    @staticmethod
    def case_path(case: Case) -> Path:
        """Return a path-safe derivation; never use the raw canonical case ID."""

        if not isinstance(case, Case):
            raise ContractValidationError("case_path requires an emma.case.Case")
        return Path(case.identity) / case.style_slug / str(case.variant)

    def result_case_root(self, recipe_id: str, case: Case) -> Path:
        validate_identifier(recipe_id, field="recipe_id")
        return self.results_root / recipe_id / self.case_path(case)

    def run_staging_root(self, run_id: str) -> Path:
        return self.for_run(run_id).staging_root

    def run_runtime_root(self, run_id: str) -> Path:
        return self.for_run(run_id).runtime_root

    def for_run(self, run_id: str) -> "RunStoragePaths":
        """Return the exact isolated roots made writable to one execution.

        The run-local results tree is a publication source. Validated outputs
        are later atomically published into the canonical recipe/case layout;
        a stage never receives the broad global roots as a write allowlist.
        """

        if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
            raise ContractValidationError(f"invalid run_id: {run_id!r}")
        return RunStoragePaths(
            run_id=run_id,
            data_root=self.allowed_root,
            results_root=self.results_root / run_id,
            caches_root=self.caches_root / run_id,
            runtime_root=self.runtime_root / run_id,
            staging_root=self.staging_root / run_id,
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "allowed_root": str(self.allowed_root),
            "inputs_root": str(self.inputs_root),
            "results_root": str(self.results_root),
            "caches_root": str(self.caches_root),
            "equivalence_root": str(self.equivalence_root),
            "staging_root": str(self.staging_root),
            "runtime_root": str(self.runtime_root),
        }


@dataclass(frozen=True)
class RunStoragePaths:
    """Exact, non-overlapping write allowlist for one run ID."""

    run_id: str
    data_root: Path
    results_root: Path
    caches_root: Path
    runtime_root: Path
    staging_root: Path

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not _RUN_ID.fullmatch(self.run_id):
            raise ContractValidationError(f"invalid run_id: {self.run_id!r}")
        root = _resolved_absolute(self.data_root, field="data_root")
        if root != PRODUCTION_DATA_ROOT:
            raise ContractValidationError(
                f"run data_root is fixed at {PRODUCTION_DATA_ROOT}; got {root}"
            )
        object.__setattr__(self, "data_root", root)
        expected = {
            "results_root": root / "results" / self.run_id,
            "caches_root": root / "caches" / self.run_id,
            "runtime_root": root / "runtime" / self.run_id,
            "staging_root": root / "staging" / self.run_id,
        }
        for name, canonical in expected.items():
            actual = _resolved_absolute(getattr(self, name), field=name)
            if actual != canonical:
                raise ContractValidationError(f"{name} must be exactly {canonical}")
            object.__setattr__(self, name, actual)

    @property
    def write_roots(self) -> tuple[Path, Path, Path, Path]:
        return self.results_root, self.caches_root, self.runtime_root, self.staging_root
