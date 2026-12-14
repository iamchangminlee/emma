"""Align the portrait using STAR and recover detector failures with VHAP landmarks."""

from emma.preprocessing import commands
from emma.preprocessing.context import TargetPreprocessContext
from emma.preprocessing.process import Worker
from emma.runtime.seeded_python import WorkerError


_DETECTION_FAILURE = "STAR/dlib failed to detect 68 face landmarks"


def run_landmark_alignment(context: TargetPreprocessContext, worker: Worker, *, fallback_available: bool) -> None:
    """Retry only a confirmed detector failure, using landmarks verified with the track."""
    try:
        worker.run("09-landmark-align", commands.landmark_align(context))
    except WorkerError as error:
        log = error.log
        if not fallback_available or log is None or log.is_symlink() or not log.is_file():
            raise
        if _DETECTION_FAILURE not in log.read_text(encoding="utf-8", errors="replace"):
            raise
        print("[EMMA-PREPROCESS] STAR detection failed, using saved VHAP landmarks", flush=True)
        worker.run("09-landmark-align-saved-source", commands.landmark_align_saved_source(context))
