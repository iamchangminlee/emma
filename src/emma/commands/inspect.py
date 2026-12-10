"""Read and authenticate one run of the published method."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from emma.config.paths import StoragePaths
from emma.contracts.serialization import ContractValidationError
from emma.optimization.paper_recipe import FULL_RECIPE_ID
from emma.pipeline.candidate_case import CandidateCaseError, load_case
from emma.runtime.profile import fingerprint


class InspectError(RuntimeError):
    """Raised when a run inventory cannot be resolved safely."""


_STAGES = {
    "preprocess": "preprocess/case_inputs.json",
    "map": "map/map_manifest.json",
    "optimization": "optimization/optimization_manifest.json",
    "render_source_neutral": "evaluation/_stage_receipts/render-source-neutral.json",
    "render_edited_neutral": "evaluation/_stage_receipts/render-neutral.json",
    "render_source_animation": "evaluation/_stage_receipts/render-source-animation.json",
    "render_edited_animation": "evaluation/_stage_receipts/render-animation.json",
    "image_metrics": "evaluation/_stage_receipts/image-metrics.json",
    "neutral_gcd": "evaluation/_stage_receipts/neutral-gcd.json",
    "animation_coverage": "evaluation/_stage_receipts/animation-coverage.json",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _sealed_json_status(
    path: Path, allowed_roots: Path | tuple[Path, ...]
) -> dict[str, Any]:
    if not path.exists():
        return {"status": "missing", "path": str(path)}
    if not path.is_file() or path.is_symlink():
        return {"status": "invalid", "path": str(path), "reason": "unsafe path"}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {"status": "invalid", "path": str(path), "reason": str(error)}
    if not isinstance(document, dict):
        return {"status": "invalid", "path": str(path), "reason": "not an object"}
    digest_keys = [
        key
        for key in ("manifest_payload_sha256", "receipt_payload_sha256")
        if key in document
    ]
    if len(digest_keys) != 1:
        return {
            "status": "invalid",
            "path": str(path),
            "reason": "missing or ambiguous self digest",
        }
    digest_key = digest_keys[0]
    claimed = document.pop(digest_key)
    if claimed != fingerprint(document):
        return {
            "status": "invalid",
            "path": str(path),
            "reason": "self digest mismatch",
        }
    outputs = document.get("outputs", [])
    if not isinstance(outputs, list):
        return {
            "status": "invalid",
            "path": str(path),
            "reason": "outputs is not an array",
        }
    roots = (allowed_roots,) if isinstance(allowed_roots, Path) else allowed_roots
    resolved_roots = tuple(root.resolve(strict=False) for root in roots)
    for output in outputs:
        if not isinstance(output, dict) or set(output) != {"path", "sha256", "size_bytes"}:
            return {
                "status": "invalid",
                "path": str(path),
                "reason": "invalid output record",
            }
        artifact = Path(str(output["path"]))
        resolved_artifact = artifact.resolve(strict=False)
        inside_allowed_root = False
        for resolved_root in resolved_roots:
            try:
                resolved_artifact.relative_to(resolved_root)
            except ValueError:
                continue
            inside_allowed_root = True
            break
        if not inside_allowed_root:
            return {
                "status": "invalid",
                "path": str(path),
                "reason": "output escapes run write roots",
            }
        if (
            not artifact.is_file()
            or artifact.is_symlink()
            or artifact.stat().st_size != output["size_bytes"]
            or _sha256(artifact) != output["sha256"]
        ):
            return {
                "status": "invalid",
                "path": str(path),
                "reason": f"output identity mismatch: {artifact}",
            }
    return {
        "status": "verified",
        "path": str(path),
        "kind": document.get("kind"),
        "stage_id": document.get("stage_id"),
    }


def inspect_run(
    *, case_key: str, run_id: str, recipe_id: str = FULL_RECIPE_ID
) -> dict[str, Any]:
    """Authenticate one result tree without resolving or executing its recipe."""

    try:
        case = load_case(case_key)
        production = StoragePaths.production()
        storage = production.for_run(run_id)
    except (CandidateCaseError, ContractValidationError) as error:
        raise InspectError(str(error)) from error
    case_root = (
        storage.results_root
        / FULL_RECIPE_ID
        / case.identity
        / case.style_slug
        / str(case.variant)
    )
    stages = {
        name: _sealed_json_status(
            case_root / relative,
            storage.write_roots,
        )
        for name, relative in _STAGES.items()
    }
    counts = {
        state: sum(record["status"] == state for record in stages.values())
        for state in ("verified", "missing", "invalid")
    }
    return {
        "schema_version": 1,
        "kind": "emms.full-run-inspection",
        "case": case.legacy_case_key,
        "run_id": run_id,
        "recipe_id": FULL_RECIPE_ID,
        "canonical_full_v11": True,
        "case_root": str(case_root),
        "read_only": True,
        "counts": counts,
        "complete": counts == {"verified": len(_STAGES), "missing": 0, "invalid": 0},
        "stages": stages,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, prog="emma inspect")
    parser.add_argument("--case", required=True, dest="case_key")
    parser.add_argument("--run-id", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = inspect_full_run(case_key=args.case_key, run_id=args.run_id)
    except InspectError as error:
        print(f"[EMMA-INSPECT-ERROR] {error}")
        return 2
    print(json.dumps(report, sort_keys=True, indent=2))
    if report["counts"]["invalid"]:
        print(f"[EMMA-INSPECT-INVALID] case={report['case']} run_id={report['run_id']}")
        return 2
    state = "complete" if report["complete"] else "incomplete"
    print(f"[EMMA-INSPECT-OK] state={state} case={report['case']} run_id={report['run_id']}")
    return 0


__all__ = ["InspectError", "build_parser", "inspect_full_run", "main"]
