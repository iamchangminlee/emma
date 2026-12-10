"""Run a manifest of complete EMMS cases serially on one GPU.

The queue is intentionally small: it does not reproduce the historical shard,
lock, retry, or multi-GPU launchers.  Each entry delegates to ``run_full_case``
and therefore has exactly the same scientific stages and verified-resume
rules as ``python emma.py run``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from emma.paths import EMMS_DATA_ROOT
from emma.pipeline.candidate_case import CandidateCaseError, plan_candidate_case
from emma.pipeline.full_workflow import FULL_WORKFLOW_ERRORS, run_full_case
from emma.runtime.profile import fingerprint


class BatchRunError(RuntimeError):
    """Raised before or during an unsafe serial batch execution."""


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_TOP_LEVEL_KEYS = frozenset({"schema_version", "batch_id", "cases"})
_CASE_KEYS = frozenset({"case", "run_id"})


@dataclass(frozen=True)
class BatchCase:
    """One fully resolved entry in a serial batch."""

    case_key: str
    run_id: str


@dataclass(frozen=True)
class BatchPlan:
    """Validated batch manifest plus its immutable byte identity."""

    batch_id: str
    manifest: Path
    manifest_sha256: str
    cases: tuple[BatchCase, ...]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _object(value: object, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise BatchRunError(f"{label} must be a JSON object")
    return value


def _exact_keys(value: Mapping[str, Any], allowed: frozenset[str], *, label: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise BatchRunError(f"{label} contains unknown fields: {unknown}")


def _safe_input_file(path: Path, *, label: str) -> Path:
    expanded = path.expanduser()
    if expanded.is_symlink():
        raise BatchRunError(f"missing or unsafe {label}: {expanded}")
    resolved = expanded.resolve()
    if not resolved.is_file():
        raise BatchRunError(f"missing or unsafe {label}: {resolved}")
    return resolved


def load_batch_plan(path: Path) -> BatchPlan:
    """Parse and fully preflight a serial batch before any case is started."""

    manifest = _safe_input_file(path, label="batch manifest")
    try:
        document = json.loads(manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise BatchRunError(f"invalid batch JSON: {manifest}") from error
    root = _object(document, label="batch manifest")
    _exact_keys(root, _TOP_LEVEL_KEYS, label="batch manifest")
    if root.get("schema_version") != 1:
        raise BatchRunError("batch schema_version must be 1")
    batch_id = root.get("batch_id")
    if not isinstance(batch_id, str) or _SAFE_ID.fullmatch(batch_id) is None:
        raise BatchRunError(f"invalid batch_id: {batch_id!r}")
    raw_cases = root.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise BatchRunError("batch cases must be a non-empty JSON array")

    cases: list[BatchCase] = []
    seen_case_keys: set[str] = set()
    seen_run_ids: set[str] = set()
    for index, raw in enumerate(raw_cases):
        record = _object(raw, label=f"cases[{index}]")
        _exact_keys(record, _CASE_KEYS, label=f"cases[{index}]")
        case_key = record.get("case")
        run_id = record.get("run_id")
        if not isinstance(case_key, str) or not case_key:
            raise BatchRunError(f"cases[{index}].case must be a non-empty string")
        if not isinstance(run_id, str) or _SAFE_ID.fullmatch(run_id) is None:
            raise BatchRunError(f"invalid cases[{index}].run_id: {run_id!r}")
        if case_key in seen_case_keys:
            raise BatchRunError(f"duplicate case in batch: {case_key}")
        if run_id in seen_run_ids:
            raise BatchRunError(f"duplicate run_id in batch: {run_id}")

        # Resolve the registered case and all frozen input records now.  A bad
        # later entry must not be discovered after earlier GPU work has begun.
        plan_candidate_case(case_key=case_key, run_id=run_id)
        cases.append(
            BatchCase(
                case_key=case_key,
                run_id=run_id,
            )
        )
        seen_case_keys.add(case_key)
        seen_run_ids.add(run_id)

    return BatchPlan(
        batch_id=batch_id,
        manifest=manifest,
        manifest_sha256=_sha256(manifest),
        cases=tuple(cases),
    )


def _status_path(batch_id: str) -> Path:
    return EMMS_DATA_ROOT / "results" / "_batch" / batch_id / "status.json"


def _write_status(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink() or (os.path.lexists(path) and path.is_symlink()):
        raise BatchRunError(f"unsafe batch status path: {path}")
    sealed = dict(document)
    sealed["status_payload_sha256"] = fingerprint(sealed)
    payload = (
        json.dumps(sealed, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    descriptor = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
        0o444,
    )
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise BatchRunError("short write while publishing batch status")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(temporary, path)


def run_batch(
    plan: BatchPlan,
    *,
    gpu: int = 0,
    batch_size: int = 16,
    save_video: bool = False,
    keep_going: bool = False,
) -> Path:
    """Execute every manifest entry sequentially through ``run_full_case``."""

    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise BatchRunError("gpu must be a non-negative integer")
    if batch_size <= 0:
        raise BatchRunError("batch_size must be positive")
    status_path = _status_path(plan.batch_id)
    base: dict[str, Any] = {
        "schema_version": 1,
        "kind": "emms.serial-full-case-batch-status",
        "batch_id": plan.batch_id,
        "manifest": str(plan.manifest),
        "manifest_sha256": plan.manifest_sha256,
        "execution": {
            "gpu": gpu,
            "batch_size": batch_size,
            "save_video": save_video,
            "keep_going": keep_going,
            "parallel_workers": 1,
        },
        "status": "running",
        "cases": [],
    }
    if os.path.lexists(status_path):
        if not status_path.is_file() or status_path.is_symlink():
            raise BatchRunError(f"unsafe existing batch status: {status_path}")
        try:
            previous = json.loads(status_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise BatchRunError(f"invalid existing batch status: {status_path}") from error
        try:
            claimed_status_sha256 = previous.pop("status_payload_sha256")
        except KeyError as error:
            raise BatchRunError(
                f"unsealed existing batch status: {status_path}"
            ) from error
        if claimed_status_sha256 != fingerprint(previous):
            raise BatchRunError(f"batch status fingerprint mismatch: {status_path}")
        if (
            previous.get("batch_id") != plan.batch_id
            or previous.get("manifest_sha256") != plan.manifest_sha256
            or previous.get("execution") != base["execution"]
        ):
            raise BatchRunError(
                "existing batch status belongs to different inputs or settings; "
                "choose a new batch_id"
            )
    _write_status(status_path, base)

    failures = 0
    records: list[dict[str, Any]] = []
    for index, case in enumerate(plan.cases, start=1):
        print(
            f"[EMMA-BATCH] batch={plan.batch_id} item={index}/{len(plan.cases)} "
            f"case={case.case_key} run_id={case.run_id} status=starting",
            flush=True,
        )
        try:
            result = run_full_case(
                case_key=case.case_key,
                run_id=case.run_id,
                gpu=gpu,
                batch_size=batch_size,
                save_video=save_video,
            )
            record = {
                "case": case.case_key,
                "run_id": case.run_id,
                "status": "completed",
                "outputs": {
                    key: str(value)
                    for key, value in asdict(result).items()
                    if isinstance(value, Path)
                },
            }
        except FULL_WORKFLOW_ERRORS as error:
            failures += 1
            record = {
                "case": case.case_key,
                "run_id": case.run_id,
                "status": "failed",
                "error": str(error),
            }
            print(
                f"[EMMA-BATCH-CASE-ERROR] case={case.case_key} error={error}",
                flush=True,
            )
        records.append(record)
        base["cases"] = records
        base["status"] = "running" if not failures else "running_with_failures"
        _write_status(status_path, base)
        if failures and not keep_going:
            base["status"] = "failed"
            _write_status(status_path, base)
            raise BatchRunError(
                f"batch stopped after failure in {case.case_key}; status={status_path}"
            )

    base["status"] = "completed" if failures == 0 else "completed_with_failures"
    base["completed_count"] = len(plan.cases) - failures
    base["failed_count"] = failures
    _write_status(status_path, base)
    print(
        f"[EMMA-BATCH-OK] batch={plan.batch_id} status={base['status']} "
        f"receipt={status_path}",
        flush=True,
    )
    return status_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, prog="emma batch")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        plan = load_batch_plan(arguments.manifest)
        run_batch(
            plan,
            gpu=arguments.gpu,
            batch_size=arguments.batch_size,
            save_video=arguments.save_video,
            keep_going=arguments.keep_going,
        )
    except (BatchRunError, CandidateCaseError) as error:
        print(f"[EMMA-BATCH-ERROR] {error}")
        return 2
    return 0


__all__ = [
    "BatchCase",
    "BatchPlan",
    "BatchRunError",
    "build_parser",
    "load_batch_plan",
    "main",
    "run_batch",
]
