"""Create and execute the deterministic Full-v11 paper batch."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re

from emma.case import canonical_style_slug
from emma.paths import EMMS_DATA_ROOT, EMMS_SOURCE_ROOT


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
CASE_SET = EMMS_SOURCE_ROOT / "configs" / "cases" / "effective_280.json"
PROTOCOL = (
    EMMS_SOURCE_ROOT / "configs" / "protocols" / "emms_paper_evaluation_v1.json"
)
MANIFEST_ROOT = EMMS_DATA_ROOT / "runtime" / "batch-manifests"


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON document must be an object: {path}")
    return value


def create_manifest(batch_id: str) -> Path:
    if _SAFE_ID.fullmatch(batch_id) is None:
        raise ValueError(f"invalid batch id: {batch_id!r}")
    protocol = _json(PROTOCOL)
    benchmark = protocol["benchmark"]
    allowed = {
        (identity, style, variant)
        for identity in benchmark["identity_ids"]
        for style in benchmark["styles"]
        for variant in benchmark["variants"]
    }
    selected = [
        case
        for case in _json(CASE_SET)["cases"]
        if (case["identity"], case["style"], case["variant"]) in allowed
    ]
    if len(selected) != 224:
        raise ValueError(f"expected 224 paper cases, got {len(selected)}")
    cases = []
    for case in selected:
        key = case["legacy_case_key"]
        style = canonical_style_slug(case["style"])
        run_id = f"{batch_id}-{case['identity']}-{style}-v{case['variant']}"
        cases.append({"case": key, "run_id": run_id})
    document = {
        "schema_version": 1,
        "batch_id": batch_id,
        "cases": cases,
    }
    MANIFEST_ROOT.mkdir(parents=True, exist_ok=True)
    output = MANIFEST_ROOT / f"{batch_id}.json"
    if os.path.lexists(output):
        existing = json.loads(output.read_text(encoding="utf-8"))
        if existing != document:
            raise ValueError(f"existing manifest differs: {output}")
        return output
    with output.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, sort_keys=True, indent=2, ensure_ascii=False)
        stream.write("\n")
    return output


def run_paper224(
    *,
    batch_id: str,
    gpu: int = 0,
    batch_size: int = 16,
    save_video: bool = False,
    keep_going: bool = True,
) -> tuple[Path, Path]:
    """Run all Full cases serially, then aggregate the measured paper metrics."""

    from emma.commands.batch import load_batch_plan, run_batch
    from emma.results.paper224_validation import summarize_manifest

    manifest = create_manifest(batch_id)
    print(f"[EMMA-PAPER224-MANIFEST-OK] path={manifest}", flush=True)
    plan = load_batch_plan(manifest)
    status = run_batch(
        plan,
        gpu=gpu,
        batch_size=batch_size,
        save_video=save_video,
        keep_going=keep_going,
    )
    _require_completed_batch(status)
    summary = status.parent / "paper_metrics.json"
    summary.write_text(json.dumps(summarize_manifest(manifest), indent=2) + "\n", encoding="utf-8")
    print(
        f"[EMMA-PAPER224-OK] status={status} summary={summary}",
        flush=True,
    )
    return status, summary


def _require_completed_batch(status: Path) -> None:
    document = _json(status)
    cases = document.get("cases")
    failures = (
        [record.get("case") for record in cases if record.get("status") != "completed"]
        if isinstance(cases, list)
        else []
    )
    if (
        document.get("status") != "completed"
        or document.get("completed_count") != 224
        or failures
    ):
        raise RuntimeError(
            f"paper224 batch is incomplete; status={document.get('status')} "
            f"completed={document.get('completed_count')} failures={failures}; "
            f"receipt={status}"
        )


__all__ = ["create_manifest", "run_paper224"]
