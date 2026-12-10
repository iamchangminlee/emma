"""Align the portrait using STAR and recover detector failures with VHAP landmarks."""

from pathlib import Path
from typing import Any, Mapping

from emma.preprocessing import commands
from emma.preprocessing.context import TargetPreprocessContext
from emma.preprocessing.process import PreprocessProcessError, run_process
from emma.runtime.integrity import sha256_file


_DETECTION_FAILURE = "STAR/dlib failed to detect 68 face landmarks"


def _failure_record(error: PreprocessProcessError) -> dict[str, Any]:
    record: dict[str, Any] = {
        "error": str(error),
        "stage_id": error.stage_id,
        "returncode": error.returncode,
    }
    if error.log is not None and error.log.is_file() and not error.log.is_symlink():
        record["log"] = str(error.log)
        record["log_sha256"] = sha256_file(error.log)
    return record


def _is_detection_failure(error: PreprocessProcessError) -> bool:
    if error.log is None or not error.log.is_file() or error.log.is_symlink():
        return False
    return _DETECTION_FAILURE in error.log.read_text(
        encoding="utf-8", errors="replace"
    )


def run_landmark_alignment(
    context: TargetPreprocessContext,
    *,
    environment: Mapping[str, str],
    python: Path,
) -> dict[str, Any]:
    options = dict(environment=environment, log_root=context.paths.logs, python=python)
    try:
        return run_process(
            "09-landmark-align", [python, *commands.landmark_align(context)[1:]], **options
        )
    except PreprocessProcessError as error:
        if not _is_detection_failure(error):
            raise
        primary_failure = _failure_record(error)

    print("[EMMA-PREPROCESS] stage=09-landmark-align status=fallback backend=saved_vhap", flush=True)
    command = commands.landmark_align_saved_source(context)
    record = run_process("09-landmark-align-saved-source", [python, *command[1:]], **options)
    record["landmark_fallback"] = {"primary_failure": primary_failure, "selected_backend": "saved_vhap_star_source_plus_star_target"}
    return record
