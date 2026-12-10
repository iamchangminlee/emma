"""Build authenticated side-by-side views and metric summaries for one case."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont

from emma.config.paths import StoragePaths
from emma.contracts.serialization import validate_identifier
from emma.optimization.recipes import FULL_RECIPE_ID, OFFICIAL_ABLATIONS
from emma.paths import EMMS_DATA_ROOT
from emma.pipeline.candidate_case import load_case
from emma.runtime.profile import fingerprint
from emma.runtime.media_runtime import MediaRuntimeError, verify_media_runtime


class VisualizationError(RuntimeError):
    """Raised when result artifacts cannot be authenticated or compared."""


RECIPE_ALIASES = {
    "full": FULL_RECIPE_ID,
    **{name: definition.recipe_id for name, definition in OFFICIAL_ABLATIONS.items()},
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(EMMS_DATA_ROOT)
    except ValueError as error:
        raise VisualizationError(f"result artifact escapes EMMS data root: {path}") from error
    if not resolved.is_file() or resolved.is_symlink() or resolved.stat().st_size == 0:
        raise VisualizationError(f"missing or unsafe result artifact: {path}")
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise VisualizationError(f"missing or unsafe manifest: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise VisualizationError(f"invalid manifest: {path}") from error
    if not isinstance(document, dict):
        raise VisualizationError(f"manifest is not an object: {path}")
    claimed = document.pop("manifest_payload_sha256", None)
    if claimed != fingerprint(document):
        raise VisualizationError(f"manifest fingerprint mismatch: {path}")
    document["manifest_payload_sha256"] = claimed
    return document


def _verified_record(record: dict[str, Any]) -> Path:
    try:
        expected = record["artifact"]
        path = Path(str(expected["path"]))
    except (KeyError, TypeError) as error:
        raise VisualizationError("render record has no artifact") from error
    if _artifact(path) != expected:
        raise VisualizationError(f"render artifact identity mismatch: {path}")
    return path


def _select_render(
    manifest: dict[str, Any], *, camera_name: str, frame_order: int
) -> Path:
    matches = [
        record
        for record in manifest.get("renders", [])
        if record.get("camera_name") == camera_name
        and int(record.get("frame_order", -1)) == frame_order
    ]
    if len(matches) != 1:
        raise VisualizationError(
            f"expected one render for camera={camera_name!r}, frame={frame_order}; "
            f"found {len(matches)}"
        )
    return _verified_record(matches[0])


def _camera_frames(manifest: dict[str, Any], camera_name: str) -> list[Path]:
    records = [
        record
        for record in manifest.get("renders", [])
        if record.get("camera_name") == camera_name
    ]
    records.sort(key=lambda record: int(record.get("frame_order", -1)))
    if not records or [int(record["frame_order"]) for record in records] != list(
        range(len(records))
    ):
        raise VisualizationError(
            f"animation frames are incomplete for camera={camera_name!r}"
        )
    return [_verified_record(record) for record in records]


def _result_root(run_id: str, recipe_id: str, case_key: str) -> Path:
    validate_identifier(recipe_id, field="recipe_id")
    case = load_case(case_key)
    storage = StoragePaths.production().for_run(run_id)
    return storage.results_root / recipe_id / StoragePaths.case_path(case)


def _resolve_recipes(values: Sequence[str]) -> list[tuple[str, str]]:
    resolved: list[tuple[str, str]] = []
    seen: set[str] = set()
    by_id = {
        definition.recipe_id: name
        for name, definition in OFFICIAL_ABLATIONS.items()
    }
    by_id[FULL_RECIPE_ID] = "full"
    for value in values:
        recipe_id = RECIPE_ALIASES.get(value, value)
        validate_identifier(recipe_id, field="recipe_id")
        if recipe_id not in by_id:
            raise VisualizationError(
                f"unsupported comparison recipe {value!r}; use full or one of "
                f"{sorted(OFFICIAL_ABLATIONS)}"
            )
        if recipe_id in seen:
            raise VisualizationError(f"duplicate comparison recipe: {value}")
        seen.add(recipe_id)
        resolved.append((by_id[recipe_id], recipe_id))
    if not resolved:
        raise VisualizationError("at least one recipe is required")
    return resolved


def _render_manifest(root: Path, role: str, scope: str) -> dict[str, Any]:
    relative = (
        Path("evaluation/source_reference") / scope / "render_manifest.json"
        if role == "source"
        else Path("evaluation/renders") / scope / "render_manifest.json"
    )
    document = _load_manifest(root / relative)
    if document.get("scope") != scope:
        raise VisualizationError(f"render scope mismatch: {root / relative}")
    return document


def _metric_summary(root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for scope in ("neutral", "animation"):
        path = root / "evaluation/metrics/image" / scope / "metrics.json"
        if path.is_file():
            result[scope] = _load_manifest(path).get("summary", {})
    gcd_path = root / "evaluation/metrics/gcd/gcd.json"
    if gcd_path.is_file():
        result["gcd"] = _load_manifest(gcd_path).get("row", {}).get("gcd")
    coverage_root = root / "evaluation/metrics/coverage/animation"
    if coverage_root.is_dir() and not coverage_root.is_symlink():
        candidates = sorted(coverage_root.glob("*/coverage.json"))
        if len(candidates) > 1:
            raise VisualizationError(f"ambiguous Coverage outputs: {coverage_root}")
        if candidates:
            summary = _load_manifest(candidates[0]).get("summary", {})
            result["coverage"] = summary.get("coverage", {}).get("mean")
    return result


def _scaled_rgb(path: Path, panel_width: int) -> Image.Image:
    with Image.open(path) as source:
        image = source.convert("RGB")
    height = max(1, round(image.height * panel_width / image.width))
    return image.resize((panel_width, height), Image.Resampling.LANCZOS)


def compose_panel(
    entries: Sequence[tuple[str, Path]], output: Path, *, panel_width: int
) -> None:
    if panel_width < 64:
        raise VisualizationError("panel_width must be at least 64")
    images = [(label, _scaled_rgb(path, panel_width)) for label, path in entries]
    header = 34
    height = header + max(image.height for _, image in images)
    canvas = Image.new("RGB", (panel_width * len(images), height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, (label, image) in enumerate(images):
        x = index * panel_width
        draw.text((x + 10, 10), label, fill="black", font=font)
        canvas.paste(image, (x, header))
    canvas.save(output, format="PNG")


def _write_metrics(
    output: Path, rows: list[dict[str, Any]]
) -> tuple[Path, Path]:
    fields = [
        "label",
        "recipe_id",
        "scope",
        "clip_s",
        "clip_c",
        "styleid",
        "gcd",
        "coverage",
    ]
    csv_path = output / "metrics.csv"
    with csv_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    markdown_path = output / "metrics.md"
    lines = [
        "| Variant | Scope | CLIP-S | CLIP-C | StyleID | GCD | Coverage |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        values = [
            row["label"],
            row["scope"],
            *[
                "" if row[name] is None else f"{float(row[name]):.6f}"
                for name in ("clip_s", "clip_c", "styleid", "gcd", "coverage")
            ],
        ]
        lines.append("| " + " | ".join(values) + " |")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, markdown_path


def _summary_rows(
    recipes: Sequence[tuple[str, str, Path]], metrics: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, recipe_id, _root in recipes:
        summary = metrics[label]
        scopes = [scope for scope in ("neutral", "animation") if scope in summary]
        if not scopes:
            scopes = ["unavailable"]
        for scope in scopes:
            image = summary.get(scope, {})
            rows.append(
                {
                    "label": label,
                    "recipe_id": recipe_id,
                    "scope": scope,
                    "clip_s": image.get("clip_s", {}).get("mean"),
                    "clip_c": image.get("clip_c", {}).get("mean"),
                    "styleid": image.get("styleid", {}).get("mean"),
                    "gcd": summary.get("gcd") if scope == "neutral" else None,
                    "coverage": (
                        summary.get("coverage") if scope == "animation" else None
                    ),
                }
            )
    return rows


def _video(
    *,
    output: Path,
    entries: Sequence[tuple[str, list[Path]]],
    panel_width: int,
    fps: int,
) -> Path:
    counts = {len(paths) for _, paths in entries}
    if len(counts) != 1:
        raise VisualizationError(f"animation frame counts differ: {sorted(counts)}")
    frame_root = output / ".animation_frames"
    frame_root.mkdir()
    try:
        for index in range(counts.pop()):
            compose_panel(
                [(label, paths[index]) for label, paths in entries],
                frame_root / f"{index:05d}.png",
                panel_width=panel_width,
            )
        try:
            ffmpeg = verify_media_runtime()["ffmpeg"]["path"]
        except (KeyError, MediaRuntimeError) as error:
            raise VisualizationError(
                "the sealed FFmpeg runtime is unavailable for comparison video"
            ) from error
        video_path = output / "animation_comparison_hq.mp4"
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(frame_root / "%05d.png"),
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                "14",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-pix_fmt",
                "yuv420p",
                str(video_path),
            ],
            check=True,
            stdin=subprocess.DEVNULL,
        )
        return video_path
    except subprocess.CalledProcessError as error:
        raise VisualizationError("ffmpeg failed to encode comparison video") from error
    finally:
        if frame_root.is_dir():
            for path in frame_root.iterdir():
                path.unlink()
            frame_root.rmdir()


def _safe_output(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    try:
        resolved.relative_to(EMMS_DATA_ROOT)
    except ValueError as error:
        raise VisualizationError(
            f"visualization output must be under {EMMS_DATA_ROOT}: {path}"
        ) from error
    if resolved == EMMS_DATA_ROOT:
        raise VisualizationError("visualization output cannot be the EMMS data root")
    if resolved.exists():
        if not resolved.is_dir() or resolved.is_symlink() or any(resolved.iterdir()):
            raise VisualizationError(f"visualization output is not an empty directory: {resolved}")
    else:
        resolved.mkdir(parents=True)
    return resolved


def create_comparison(
    *,
    case_key: str,
    run_id: str,
    recipe_names: Sequence[str],
    output: Path | None = None,
    scope: str = "both",
    neutral_camera: str = "n01_upper-third",
    animation_camera: str = "n03_upper-third",
    animation_frame: int = 0,
    panel_width: int = 512,
    save_video: bool = False,
    video_fps: int = 25,
) -> Path:
    """Create one deterministic, authenticated case comparison directory."""

    if scope not in {"neutral", "animation", "both"}:
        raise VisualizationError("scope must be neutral, animation, or both")
    if animation_frame < 0 or video_fps <= 0:
        raise VisualizationError("animation_frame must be non-negative and fps positive")
    if save_video and scope == "neutral":
        raise VisualizationError("comparison video requires animation scope")
    recipes = [
        (label, recipe_id, _result_root(run_id, recipe_id, case_key))
        for label, recipe_id in _resolve_recipes(recipe_names)
    ]
    config = {
        "case": case_key,
        "run_id": run_id,
        "recipes": [recipe_id for _, recipe_id, _ in recipes],
        "scope": scope,
        "neutral_camera": neutral_camera,
        "animation_camera": animation_camera,
        "animation_frame": animation_frame,
        "panel_width": panel_width,
        "save_video": save_video,
        "video_fps": video_fps,
    }
    if output is None:
        case = load_case(case_key)
        output = (
            EMMS_DATA_ROOT
            / "visualizations"
            / run_id
            / StoragePaths.case_path(case)
            / f"comparison-{fingerprint(config)[:12]}"
        )
    output = _safe_output(output)

    metrics = {label: _metric_summary(root) for label, _, root in recipes}
    artifacts: dict[str, Any] = {}
    source_root = recipes[0][2]
    if scope in {"neutral", "both"}:
        source = _select_render(
            _render_manifest(source_root, "source", "neutral"),
            camera_name=neutral_camera,
            frame_order=0,
        )
        images = [("Source", source)]
        for label, _recipe_id, root in recipes:
            images.append(
                (
                    label,
                    _select_render(
                        _render_manifest(root, "edited", "neutral"),
                        camera_name=neutral_camera,
                        frame_order=0,
                    ),
                )
            )
        path = output / "neutral_comparison.png"
        compose_panel(images, path, panel_width=panel_width)
        artifacts["neutral_panel"] = _artifact(path)

    if scope in {"animation", "both"}:
        source_manifest = _render_manifest(source_root, "source", "animation")
        source = _select_render(
            source_manifest,
            camera_name=animation_camera,
            frame_order=animation_frame,
        )
        images = [("Source", source)]
        edited_manifests: list[tuple[str, dict[str, Any]]] = []
        for label, _recipe_id, root in recipes:
            manifest = _render_manifest(root, "edited", "animation")
            edited_manifests.append((label, manifest))
            images.append(
                (
                    label,
                    _select_render(
                        manifest,
                        camera_name=animation_camera,
                        frame_order=animation_frame,
                    ),
                )
            )
        path = output / "animation_comparison.png"
        compose_panel(images, path, panel_width=panel_width)
        artifacts["animation_panel"] = _artifact(path)
        if save_video:
            video_entries = [
                ("Source", _camera_frames(source_manifest, animation_camera)),
                *[
                    (label, _camera_frames(manifest, animation_camera))
                    for label, manifest in edited_manifests
                ],
            ]
            artifacts["animation_video"] = _artifact(
                _video(
                    output=output,
                    entries=video_entries,
                    panel_width=panel_width,
                    fps=video_fps,
                )
            )

    rows = _summary_rows(recipes, metrics)
    csv_path, markdown_path = _write_metrics(output, rows)
    artifacts["metrics_csv"] = _artifact(csv_path)
    artifacts["metrics_markdown"] = _artifact(markdown_path)
    manifest = {
        "schema_version": 1,
        "kind": "emms.result-comparison",
        "config": config,
        "metrics": metrics,
        "artifacts": artifacts,
    }
    manifest["manifest_payload_sha256"] = fingerprint(manifest)
    path = output / "comparison.json"
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


__all__ = [
    "RECIPE_ALIASES",
    "VisualizationError",
    "compose_panel",
    "create_comparison",
]
