"""Align the portrait using STAR and recover detector failures with VHAP landmarks."""

from emma.preprocessing import commands
from emma.preprocessing.context import TargetPreprocessContext
from emma.preprocessing.process import Worker
from emma.runtime.seeded_python import WorkerError
from emma.runtime.integrity import sha256_file


_DETECTION_FAILURE = "STAR/dlib failed to detect 68 face landmarks"


def run_landmark_alignment(context: TargetPreprocessContext, worker: Worker, *, fallback_available: bool) -> dict:
    """Retry only a confirmed detector failure, using landmarks verified with the track."""
    try:
        return worker.run("09-landmark-align", commands.landmark_align(context))
    except WorkerError as error:
        log = error.log
        if not fallback_available or log is None or log.is_symlink() or not log.is_file():
            raise
        if _DETECTION_FAILURE not in log.read_text(encoding="utf-8", errors="replace"):
            raise
        failure = {
            "error": str(error), "stage_id": error.stage_id, "returncode": error.returncode,
            "log": str(log), "log_sha256": sha256_file(log),
        }

    print("[EMMA-PREPROCESS] stage=09-landmark-align status=fallback backend=saved_vhap", flush=True)
    record = worker.run("09-landmark-align-saved-source", commands.landmark_align_saved_source(context))
    record["landmark_fallback"] = {
        "primary_failure": failure, "selected_backend": "saved_vhap_star_source_plus_star_target",
    }
    return record
