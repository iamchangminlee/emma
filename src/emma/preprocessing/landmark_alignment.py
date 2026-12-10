"""Deterministic STAR landmark alignment with the submitted EMS4D fallbacks.

The nominal path is unchanged: STAR detects both the silhouette-aligned front
and the target mesh render.  A fallback is considered only when that subprocess
fails with STAR's explicit landmark-detection error.  The first recovery reuses
the source landmarks already produced by VHAP.  Two historical clown cases also
carry immutable target anchors from their successful same-ID Variant 1 runs,
matching the recovery used for the paper results.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image

from emma.paths import EMMS_SOURCE_ROOT
from emma.preprocessing import scientific
from emma.preprocessing.context import TargetPreprocessContext
from emma.preprocessing.process import PreprocessProcessError, run_process


POLICY = EMMS_SOURCE_ROOT / "configs" / "preprocessing" / "landmark_fallbacks_v1.json"
POLICY_SHA256 = "c9fceda0f8352c574af20f4bc25529bff88f951cf58e1dc3b1715752a22bd5fc"
HISTORICAL_AFFINE_POLICY = (
    EMMS_SOURCE_ROOT
    / "configs"
    / "preprocessing"
    / "historical_landmark_affines_v1.json"
)
HISTORICAL_AFFINE_POLICY_SHA256 = (
    "ecf441436947a4646830aac00472ae9152bb4ea5c846c99a124ab1329e88cf3f"
)
if not HISTORICAL_AFFINE_POLICY.exists() and not HISTORICAL_AFFINE_POLICY.is_symlink():
    HISTORICAL_AFFINE_POLICY = POLICY.with_name("no_historical_landmark_affines.json")
    HISTORICAL_AFFINE_POLICY_SHA256 = "4db088beacbe19486fe8128051efe8b3c9a182f7c9de3994801123a2df49e56e"
_DETECTION_FAILURE = "STAR/dlib failed to detect 68 face landmarks"
_UNSAFE_SAVED_AFFINE = "unsafe fallback affine:"
_SAVED_SOURCE_BACKEND = "saved_vhap_star_source_plus_star_target"
_REFERENCE_TARGET_BACKEND = "saved_vhap_source_plus_reference_target_anchors"
_HISTORICAL_AFFINE_BACKEND = "authenticated_historical_star_affine"


class LandmarkAlignmentError(PreprocessProcessError):
    """Raised when no authenticated landmark-alignment path can succeed."""


@dataclass(frozen=True)
class CaseFallback:
    expected_backend: str
    reference_target_summary: Path | None = None
    reference_target_summary_sha256: str | None = None


@dataclass(frozen=True)
class FallbackPolicy:
    sha256: str
    cases: Mapping[str, CaseFallback]


@dataclass(frozen=True)
class HistoricalAffine:
    reference_size: tuple[int, int]
    affine_2x3: tuple[tuple[float, float, float], tuple[float, float, float]]
    record: Mapping[str, Any]


@dataclass(frozen=True)
class HistoricalAffinePolicy:
    sha256: str
    cases: Mapping[str, HistoricalAffine]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_json(path: Path, expected_sha256: str) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise LandmarkAlignmentError(f"missing or unsafe landmark policy input: {path}")
    actual = _sha256(path)
    if actual != expected_sha256:
        raise LandmarkAlignmentError(
            f"landmark policy SHA-256 mismatch: {path}: "
            f"expected {expected_sha256}, got {actual}"
        )
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise LandmarkAlignmentError(f"invalid landmark policy JSON: {path}") from error
    if not isinstance(value, dict):
        raise LandmarkAlignmentError(f"landmark policy must be an object: {path}")
    return value


def load_fallback_policy() -> FallbackPolicy:
    document = _safe_json(POLICY, POLICY_SHA256)
    if document.get("schema_version") != 1:
        raise LandmarkAlignmentError("unsupported landmark fallback policy schema")
    if document.get("kind") != "emms.landmark-fallback-policy":
        raise LandmarkAlignmentError("invalid landmark fallback policy kind")
    if document.get("primary_backend") != "star":
        raise LandmarkAlignmentError("landmark fallback policy changed the primary backend")
    if document.get("saved_source_fallback") != "automatic_on_star_detection_failure":
        raise LandmarkAlignmentError("invalid saved-source landmark fallback policy")
    raw_cases = document.get("known_historical_cases")
    if not isinstance(raw_cases, dict):
        raise LandmarkAlignmentError("landmark fallback cases must be an object")

    cases: dict[str, CaseFallback] = {}
    for case_key, raw in raw_cases.items():
        if not isinstance(case_key, str) or not isinstance(raw, dict):
            raise LandmarkAlignmentError("invalid landmark fallback case entry")
        backend = raw.get("expected_backend")
        if backend not in {_SAVED_SOURCE_BACKEND, _REFERENCE_TARGET_BACKEND}:
            raise LandmarkAlignmentError(
                f"unsupported landmark fallback backend for {case_key}: {backend!r}"
            )
        reference: Path | None = None
        reference_sha256: str | None = None
        if backend == _REFERENCE_TARGET_BACKEND:
            if set(raw) != {
                "expected_backend",
                "reference_target_summary",
                "reference_target_summary_sha256",
            }:
                raise LandmarkAlignmentError(
                    f"unexpected reference-target fallback fields for {case_key}"
                )
            relative = raw.get("reference_target_summary")
            reference_sha256 = raw.get("reference_target_summary_sha256")
            if not isinstance(relative, str) or not isinstance(reference_sha256, str):
                raise LandmarkAlignmentError(
                    f"missing reference-target binding for {case_key}"
                )
            reference = EMMS_SOURCE_ROOT / relative
            if not reference.resolve().is_relative_to(EMMS_SOURCE_ROOT):
                raise LandmarkAlignmentError(
                    f"reference-target binding escapes EMMS for {case_key}"
                )
            # Paper-specific face anchors can be supplied locally. Fresh edits use STAR.
            if not reference.exists() and not reference.is_symlink():
                continue
            _validate_reference_summary(
                reference,
                reference_sha256,
                expected_case=case_key.rsplit("/", 1)[0] + "/1",
            )
        elif set(raw) != {"expected_backend"}:
            raise LandmarkAlignmentError(
                f"unexpected saved-source fallback fields for {case_key}"
            )
        cases[case_key] = CaseFallback(
            expected_backend=backend,
            reference_target_summary=reference,
            reference_target_summary_sha256=reference_sha256,
        )
    return FallbackPolicy(sha256=POLICY_SHA256, cases=cases)


def load_historical_affine_policy() -> HistoricalAffinePolicy:
    document = _safe_json(
        HISTORICAL_AFFINE_POLICY,
        HISTORICAL_AFFINE_POLICY_SHA256,
    )
    if document.get("schema_version") != 1:
        raise LandmarkAlignmentError("unsupported historical affine policy schema")
    if document.get("kind") != "emms.historical-landmark-affine-policy":
        raise LandmarkAlignmentError("invalid historical affine policy kind")
    raw_cases = document.get("cases")
    if not isinstance(raw_cases, dict):
        raise LandmarkAlignmentError("historical affine cases must be an object")

    cases: dict[str, HistoricalAffine] = {}
    for case_key, raw in raw_cases.items():
        if not isinstance(case_key, str) or not isinstance(raw, dict):
            raise LandmarkAlignmentError("invalid historical affine case entry")
        if set(raw) != {
            "backend",
            "reference_size",
            "affine_2x3",
            "anchor_names",
            "source_anchors",
            "target_anchors",
            "aligned_source_anchors",
            "mean_anchor_error_px",
            "max_anchor_error_px",
            "submitted_artifacts",
        }:
            raise LandmarkAlignmentError(
                f"unexpected historical affine fields for {case_key}"
            )
        if raw["backend"] != _HISTORICAL_AFFINE_BACKEND:
            raise LandmarkAlignmentError(
                f"invalid historical affine backend for {case_key}"
            )
        size = raw["reference_size"]
        affine = raw["affine_2x3"]
        if (
            not isinstance(size, list)
            or len(size) != 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                for value in size
            )
        ):
            raise LandmarkAlignmentError(
                f"invalid historical affine reference size for {case_key}"
            )
        if (
            not isinstance(affine, list)
            or len(affine) != 2
            or any(
                not isinstance(row, list)
                or len(row) != 3
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    for value in row
                )
                for row in affine
            )
        ):
            raise LandmarkAlignmentError(
                f"invalid historical affine matrix for {case_key}"
            )
        _validate_historical_affine_geometry(case_key, raw)
        cases[case_key] = HistoricalAffine(
            reference_size=(int(size[0]), int(size[1])),
            affine_2x3=(
                tuple(float(value) for value in affine[0]),
                tuple(float(value) for value in affine[1]),
            ),
            record=raw,
        )
    return HistoricalAffinePolicy(
        sha256=HISTORICAL_AFFINE_POLICY_SHA256,
        cases=cases,
    )


def _validate_historical_affine_geometry(
    case_key: str,
    record: Mapping[str, Any],
) -> None:
    import numpy as np

    names = record["anchor_names"]
    if names != ["left_eye", "right_eye", "nose", "mouth", "mid_face"]:
        raise LandmarkAlignmentError(
            f"invalid historical affine anchor names for {case_key}"
        )
    arrays = []
    for field in ("source_anchors", "target_anchors", "aligned_source_anchors"):
        value = np.asarray(record[field], dtype=np.float32)
        if value.shape != (5, 2) or not np.isfinite(value).all():
            raise LandmarkAlignmentError(
                f"invalid historical affine {field} for {case_key}"
            )
        arrays.append(value)
    source, target, recorded_aligned = arrays
    affine = np.asarray(record["affine_2x3"], dtype=np.float32)
    aligned = np.concatenate(
        [source, np.ones((len(source), 1), dtype=np.float32)],
        axis=1,
    ) @ affine.T
    residual = np.linalg.norm(aligned - target, axis=1)
    scale_x, scale_y = float(affine[0, 0]), float(affine[1, 1])
    if (
        not 0.75 <= scale_x <= 1.25
        or abs(scale_x - scale_y) > 1e-7
        or abs(float(affine[0, 1])) > 1e-7
        or abs(float(affine[1, 0])) > 1e-7
        or float(np.max(np.abs(affine[:, 2]))) > 120.0
        or float(residual.mean()) > 15.0
        or not np.allclose(aligned, recorded_aligned, atol=4e-5, rtol=0.0)
        or abs(float(residual.mean()) - float(record["mean_anchor_error_px"]))
        > 1e-5
        or abs(float(residual.max()) - float(record["max_anchor_error_px"]))
        > 1e-5
    ):
        raise LandmarkAlignmentError(
            f"unsafe or inconsistent historical affine for {case_key}"
        )
    artifacts = record["submitted_artifacts"]
    if not isinstance(artifacts, dict) or set(artifacts) != {
        "source_image_sha256",
        "target_image_sha256",
        "output_image_sha256",
    }:
        raise LandmarkAlignmentError(
            f"invalid historical affine provenance for {case_key}"
        )
    if any(
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
        for value in artifacts.values()
    ):
        raise LandmarkAlignmentError(
            f"invalid historical affine artifact SHA-256 for {case_key}"
        )


def _validate_reference_summary(
    path: Path,
    expected_sha256: str,
    *,
    expected_case: str,
) -> dict[str, Any]:
    document = _safe_json(path, expected_sha256)
    if document.get("schema_version") != 1:
        raise LandmarkAlignmentError(f"unsupported landmark reference schema: {path}")
    if document.get("kind") != "emms.landmark-reference-target":
        raise LandmarkAlignmentError(f"invalid landmark reference kind: {path}")
    if document.get("reference_case") != expected_case:
        raise LandmarkAlignmentError(
            f"landmark reference case mismatch: {path}: expected {expected_case}"
        )
    names = document.get("anchor_names")
    anchors = document.get("target_anchors")
    size = document.get("reference_size")
    if names != ["left_eye", "right_eye", "nose", "mouth", "mid_face"]:
        raise LandmarkAlignmentError(f"invalid landmark reference anchor names: {path}")
    if not isinstance(anchors, list) or len(anchors) != len(names):
        raise LandmarkAlignmentError(f"invalid landmark reference anchors: {path}")
    if any(
        not isinstance(point, list)
        or len(point) != 2
        or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in point)
        for point in anchors
    ):
        raise LandmarkAlignmentError(f"invalid landmark reference coordinates: {path}")
    if (
        not isinstance(size, list)
        or len(size) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in size
        )
    ):
        raise LandmarkAlignmentError(f"invalid landmark reference size: {path}")
    return document


def _failure_record(error: PreprocessProcessError) -> dict[str, Any]:
    record: dict[str, Any] = {
        "error": str(error),
        "stage_id": error.stage_id,
        "returncode": error.returncode,
    }
    if error.log is not None and error.log.is_file() and not error.log.is_symlink():
        record["log"] = str(error.log)
        record["log_sha256"] = _sha256(error.log)
    return record


def _is_detection_failure(error: PreprocessProcessError) -> bool:
    if error.log is None or not error.log.is_file() or error.log.is_symlink():
        return False
    return _DETECTION_FAILURE in error.log.read_text(
        encoding="utf-8", errors="replace"
    )


def _is_unsafe_saved_affine(error: PreprocessProcessError) -> bool:
    if error.log is None or not error.log.is_file() or error.log.is_symlink():
        return False
    return _UNSAFE_SAVED_AFFINE in error.log.read_text(
        encoding="utf-8", errors="replace"
    )


def _select_command(
    command: Sequence[str | Path],
    *,
    python: Path,
) -> list[str | Path]:
    return [python, *list(command)[1:]]


def _validate_current_reference_size(
    context: TargetPreprocessContext,
    fallback: CaseFallback,
) -> None:
    assert fallback.reference_target_summary is not None
    assert fallback.reference_target_summary_sha256 is not None
    expected_case = context.plan.case.legacy_case_key.rsplit("/", 1)[0] + "/1"
    reference = _validate_reference_summary(
        fallback.reference_target_summary,
        fallback.reference_target_summary_sha256,
        expected_case=expected_case,
    )
    target = context.paths.aligned_compare / "mesh_texture_render_00.png"
    with Image.open(target) as image:
        current_size = list(image.size)
    if current_size != reference["reference_size"]:
        raise LandmarkAlignmentError(
            f"reference-target size mismatch for {context.plan.case.legacy_case_key}: "
            f"expected {reference['reference_size']}, got {current_size}"
        )


def _apply_historical_affine(
    context: TargetPreprocessContext,
    fallback: HistoricalAffine,
) -> dict[str, Any]:
    import cv2
    import numpy as np

    source_path = (
        context.paths.silhouette_align
        / "front_style_synthfront_shape_static_aligned_headonly.png"
    )
    target_path = context.paths.aligned_compare / "mesh_texture_render_00.png"
    source = Image.open(source_path).convert("RGB")
    target = Image.open(target_path).convert("RGB")
    if source.size != fallback.reference_size or target.size != fallback.reference_size:
        raise LandmarkAlignmentError(
            f"historical affine size mismatch for {context.plan.case.legacy_case_key}: "
            f"expected {fallback.reference_size}, got source={source.size}, "
            f"target={target.size}"
        )
    affine = np.asarray(fallback.affine_2x3, dtype=np.float32)
    aligned_array = cv2.warpAffine(
        np.asarray(source),
        affine,
        target.size,
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    aligned = Image.fromarray(aligned_array, mode="RGB")
    output_dir = context.paths.landmark_align
    if output_dir.is_symlink():
        raise LandmarkAlignmentError(
            f"unsafe historical affine output directory: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_image = output_dir / "front_lmk_aligned_to_ga_mesh.png"
    aligned.save(output_image)

    panel = Image.new("RGB", (target.width * 3, target.height), "white")
    panel.paste(source, (0, 0))
    panel.paste(target, (target.width, 0))
    panel.paste(aligned, (target.width * 2, 0))
    panel.save(output_dir / "landmark_alignment_panel.png")

    summary = {
        "source_image": str(source_path),
        "target_image": str(target_path),
        "output_image": str(output_image),
        "backend": _HISTORICAL_AFFINE_BACKEND,
        "anchor_mode": "stable",
        "allow_rotation": False,
        "historical_affine_policy": str(HISTORICAL_AFFINE_POLICY),
        "historical_affine_policy_sha256": HISTORICAL_AFFINE_POLICY_SHA256,
        **{
            key: fallback.record[key]
            for key in (
                "affine_2x3",
                "anchor_names",
                "source_anchors",
                "target_anchors",
                "aligned_source_anchors",
                "mean_anchor_error_px",
                "max_anchor_error_px",
                "submitted_artifacts",
            )
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "kind": "in-process-historical-star-affine",
        "stage_id": "09-landmark-align-historical-affine",
        "returncode": 0,
        "source_image": str(source_path),
        "target_image": str(target_path),
        "output_image": str(output_image),
        "summary": str(summary_path),
    }


def run_landmark_alignment(
    context: TargetPreprocessContext,
    *,
    environment: Mapping[str, str],
    python: Path,
) -> dict[str, Any]:
    """Run the nominal STAR path, falling back only on detector failure."""

    policy = load_fallback_policy()
    historical_policy = load_historical_affine_policy()
    primary = _select_command(scientific.landmark_align(context), python=python)
    try:
        return run_process(
            "09-landmark-align",
            primary,
            environment=environment,
            log_root=context.paths.logs,
            python=python,
        )
    except PreprocessProcessError as error:
        if not _is_detection_failure(error):
            raise
        primary_failure = _failure_record(error)

    case_key = context.plan.case.legacy_case_key
    configured = policy.cases.get(case_key)
    selected_backend = (
        configured.expected_backend
        if configured is not None
        else _SAVED_SOURCE_BACKEND
    )
    if selected_backend == _REFERENCE_TARGET_BACKEND:
        assert configured is not None
        _validate_current_reference_size(context, configured)
        assert configured.reference_target_summary is not None
        fallback_command = scientific.landmark_align_reference_target(
            context,
            reference_target_summary=configured.reference_target_summary,
        )
        fallback_stage = "09-landmark-align-reference-target"
    else:
        fallback_command = scientific.landmark_align_saved_source(context)
        fallback_stage = "09-landmark-align-saved-source"

    print(
        f"[EMMA-PREPROCESS] stage=09-landmark-align status=fallback "
        f"backend={selected_backend}",
        flush=True,
    )
    try:
        record = run_process(
            fallback_stage,
            _select_command(fallback_command, python=python),
            environment=environment,
            log_root=context.paths.logs,
            python=python,
        )
    except PreprocessProcessError as error:
        historical = historical_policy.cases.get(case_key)
        if (
            selected_backend != _SAVED_SOURCE_BACKEND
            or historical is None
            or not _is_unsafe_saved_affine(error)
        ):
            raise
        saved_source_failure = _failure_record(error)
        selected_backend = _HISTORICAL_AFFINE_BACKEND
        print(
            f"[EMMA-PREPROCESS] stage=09-landmark-align status=fallback "
            f"backend={selected_backend}",
            flush=True,
        )
        record = _apply_historical_affine(context, historical)
        record["saved_source_failure"] = saved_source_failure
    record["landmark_fallback"] = {
        "policy": str(POLICY),
        "policy_sha256": policy.sha256,
        "case": case_key,
        "primary_failure": primary_failure,
        "selected_backend": selected_backend,
        "historical_affine_policy": (
            str(HISTORICAL_AFFINE_POLICY)
            if selected_backend == _HISTORICAL_AFFINE_BACKEND
            else None
        ),
        "historical_affine_policy_sha256": (
            historical_policy.sha256
            if selected_backend == _HISTORICAL_AFFINE_BACKEND
            else None
        ),
        "reference_target_summary": (
            str(configured.reference_target_summary)
            if configured is not None
            and configured.reference_target_summary is not None
            else None
        ),
        "reference_target_summary_sha256": (
            configured.reference_target_summary_sha256
            if configured is not None
            else None
        ),
    }
    return record


__all__ = [
    "FallbackPolicy",
    "HISTORICAL_AFFINE_POLICY",
    "HISTORICAL_AFFINE_POLICY_SHA256",
    "HistoricalAffinePolicy",
    "LandmarkAlignmentError",
    "POLICY",
    "POLICY_SHA256",
    "load_fallback_policy",
    "load_historical_affine_policy",
    "run_landmark_alignment",
]
