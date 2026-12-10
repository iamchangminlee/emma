"""Authenticate the pinned EMMS scientific release."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from emma.optimization.paper_recipe import resolve_execution_recipe
from emma.paths import EMMS_SOURCE_ROOT
from emma.runtime.integrity import IntegrityError, sha256_file, verified_document
from emma.runtime.profile import fingerprint


PAPER_SEAL = EMMS_SOURCE_ROOT / "configs" / "releases" / "emms_gpt_full_v11_v1.json"
RELEASE_SEAL = PAPER_SEAL.with_name("emma_full_v11_v2.json")


class ReleaseVerificationError(RuntimeError):
    """Raised when the pinned scientific release cannot be authenticated."""


def _verified_source(record: Mapping[str, Any], label: str) -> Path:
    relative = record.get("path")
    if not isinstance(relative, str) or not relative:
        raise ReleaseVerificationError(f"{label} has no source path")
    path = EMMS_SOURCE_ROOT / relative
    try:
        path.resolve().relative_to(EMMS_SOURCE_ROOT.resolve())
    except ValueError as error:
        raise ReleaseVerificationError(f"{label} escapes the EMMS source root: {relative}") from error
    if (
        not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != record.get("size_bytes")
        or sha256_file(path) != record.get("sha256")
    ):
        raise ReleaseVerificationError(f"{label} identity mismatch: {relative}")
    return path


def verify_release() -> dict[str, Any]:
    """Verify the accepted Full-v11 recipe, dependencies, and source files."""

    try:
        seal = verified_document(PAPER_SEAL, "seal_sha256")
        release = verified_document(RELEASE_SEAL, "seal_sha256")
    except IntegrityError as error:
        raise ReleaseVerificationError(str(error)) from error
    if (
        seal.get("schema_version") != 1
        or seal.get("kind") != "emms.scientific-release-seal"
        or seal.get("release_id") != "emms_gpt_full_v11_v1"
    ):
        raise ReleaseVerificationError("unexpected scientific release seal")
    if seal.get("migration_baseline") != {
        "git_tag": "emms-v217-migration-baseline",
        "commit": "a99667399c4cc54fa6946d25c389d88b204e6a34",
    }:
        raise ReleaseVerificationError("accepted baseline identity mismatch")

    recipe = resolve_execution_recipe()
    if seal.get("recipe") != {
        "recipe_id": recipe.recipe_id,
        "fingerprint": recipe.fingerprint,
    }:
        raise ReleaseVerificationError("Full-v11 recipe identity mismatch")

    dependency = seal.get("scientific_dependency")
    dependency_sha256 = dependency.get("tree_sha256") if isinstance(dependency, Mapping) else None
    if dependency_sha256 != ("adbd99b82822467dc326ed5e73f9253a594fbab58339765794d140bab498901e"):
        raise ReleaseVerificationError("scientific dependency identity mismatch")

    if (
        release.get("release_id") != "emma_full_v11_v2"
        or release.get("paper_seal_sha256") != sha256_file(PAPER_SEAL)
        or release.get("recipe") != seal["recipe"]
    ):
        raise ReleaseVerificationError("EMMA source release does not match the paper recipe")
    sources = release.get("sources")
    expected_sources = {
        "routecore_backend",
        "routecore_loop",
        "routecore_runtime_installation",
    }
    if not isinstance(sources, Mapping) or set(sources) != expected_sources:
        raise ReleaseVerificationError("scientific source inventory mismatch")
    for label, record in sources.items():
        if not isinstance(record, Mapping):
            raise ReleaseVerificationError(f"invalid {label} source record")
        filename = "routecore_loop_runtime_phase" if label == "routecore_loop" else label
        if record.get("path") != f"src/emma/algorithms/{filename}.py":
            raise ReleaseVerificationError(f"unexpected {label} path")
        _verified_source(record, label)

    # This accepted summary is historical evidence, not a runtime algorithm.
    summary = seal.get("qualification_summary")
    if not isinstance(summary, dict) or fingerprint(summary) != seal.get("qualification_summary_sha256"):
        raise ReleaseVerificationError("release evidence digest mismatch")
    if (
        len(summary) != 55
        or summary.get("routecore_runtime_phase_full_status") != "qualified_runtime_phase_full_pipeline"
        or summary.get("routecore_runtime_phase_full_qualified") is not True
        or summary.get("routecore_runtime_phase_full_production_authorized") is not True
    ):
        raise ReleaseVerificationError("Full-v11 release evidence is incomplete")

    return {
        "release_id": release["release_id"],
        "loop_sha256": sources["routecore_loop"]["sha256"],
        "status": "verified",
        "seal": str(RELEASE_SEAL),
        "seal_sha256": sha256_file(RELEASE_SEAL),
        "recipe_id": recipe.recipe_id,
        "recipe_fingerprint": recipe.fingerprint,
        "dependency_tree_sha256": dependency_sha256,
    }


__all__ = ["RELEASE_SEAL", "ReleaseVerificationError", "verify_release"]
