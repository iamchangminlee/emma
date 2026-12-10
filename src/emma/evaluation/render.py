"""Render the frozen neutral or animation novel-view set for one EMMS case."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np
import torch
from torchvision.utils import save_image

from emma.evaluation.camera_geometry import (
    build_minicam_from_transforms_frame,
    install_minicam,
    pick_reference_scene_camera,
)
from emma.evaluation.gaussian_rgb_render import render
from emma.evaluation.model_loader import load_gaussian_model
from emma.evaluation.minicam import MiniCam
from emma.evaluation.provenance import (
    camera_geometry_provenance,
    checkpoint_loader_provenance,
    flame_identity_provenance,
    flame_motion_provenance,
    gaussian_rgb_renderer_provenance,
    minicam_provenance,
    model_loader_provenance,
)
from emma.evaluation.protocol import EXACT_MOTION_FIELDS, EvaluationCase, load_evaluation_case
from emma.optimization.paper_recipe import FULL_RECIPE_ID
from emma.optimization.process import sha256
from emma.runtime.profile import fingerprint

class RenderError(RuntimeError):
    """Raised when rendering cannot satisfy the frozen protocol."""


def artifact(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    if not resolved.is_file() or resolved.is_symlink() or resolved.stat().st_size == 0:
        raise RenderError(f"missing or unsafe render artifact: {path}")
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256(resolved),
    }


def fileset_artifact(paths: Iterable[Path], root: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    records: list[dict[str, Any]] = []
    resolved_root = root.resolve(strict=True)
    for path in sorted(paths):
        record = artifact(path)
        relative = str(path.resolve(strict=True).relative_to(resolved_root))
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(record["size_bytes"]).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(record["sha256"]).encode("ascii"))
        digest.update(b"\n")
        records.append({"relative_path": relative, **record})
    return {
        "root": str(resolved_root),
        "count": len(records),
        "sha256": digest.hexdigest(),
        "files": records,
    }


def _verified_optimization_manifest(case: EvaluationCase) -> dict[str, Any]:
    path = case.optimization.paths.final_manifest
    document = json.loads(path.read_text(encoding="utf-8"))
    claimed = document.pop("manifest_payload_sha256", None)
    if claimed != fingerprint(document):
        raise RenderError(f"optimization manifest fingerprint mismatch: {path}")
    if document.get("status") != "completed":
        raise RenderError(f"optimization manifest is incomplete: {path}")
    final = document["artifacts"]["final_checkpoint"]
    checkpoint = case.optimization.paths.final_checkpoint
    if Path(final["path"]) != checkpoint or final["sha256"] != sha256(checkpoint):
        raise RenderError("final checkpoint does not match its optimization manifest")
    document["manifest_payload_sha256"] = claimed
    return document


def _source_scene_transforms(source_scene: Path) -> dict[str, Any]:
    paths = [
        source_scene / name
        for name in ("transforms_train.json", "transforms_val.json", "transforms_test.json")
        if (source_scene / name).is_file()
    ]
    if not paths:
        raise RenderError(f"source scene has no split transforms: {source_scene}")
    return fileset_artifact(paths, source_scene)


def expected_inputs(case: EvaluationCase, scope: str, save_video: bool) -> dict[str, Any]:
    optimization_manifest = _verified_optimization_manifest(case)
    motion_files = sorted(case.animation_motion_dir.glob("*.npz"))
    target_shape = (
        artifact(case.optimization.inputs.target_param)
        if getattr(
            case.optimization.recipe, "target_mesh_refinement_enabled", True
        )
        else None
    )
    return {
        "protocol": artifact(case.protocol_path),
        "protocol_sha256": case.protocol_sha256,
        "renderer": artifact(Path(__file__)),
        "gaussian_rgb_renderer": gaussian_rgb_renderer_provenance(),
        "camera_geometry": camera_geometry_provenance(),
        "checkpoint_loader": checkpoint_loader_provenance(),
        "flame_identity": flame_identity_provenance(),
        "flame_motion": (
            flame_motion_provenance() if scope == "animation" else None
        ),
        "model_loader": model_loader_provenance(),
        "minicam": minicam_provenance(),
        "camera_manifest": artifact(case.camera_manifest),
        "camera_transforms": artifact(case.camera_transforms),
        "optimization_manifest": artifact(case.optimization.paths.final_manifest),
        "recipe_fingerprint": optimization_manifest["recipe_fingerprint"],
        "checkpoint": artifact(case.optimization.paths.final_checkpoint),
        "source_scene": str(case.optimization.inputs.source_scene.resolve(strict=True)),
        "source_scene_transforms": _source_scene_transforms(case.optimization.inputs.source_scene),
        "target_shape": target_shape,
        "scope": scope,
        "identity": case.optimization.plan.case.identity,
        "test_sequence": case.animation_sequence if scope == "animation" else None,
        "save_video": save_video,
        "neutral_motion": artifact(case.neutral_motion) if scope == "neutral" else None,
        "animation_motion": (
            fileset_artifact(motion_files, case.animation_motion_dir)
            if scope == "animation"
            else None
        ),
    }


def verify_render_manifest(path: Path, expected: dict[str, Any] | None = None) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise RenderError(f"missing or unsafe render manifest: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    claimed = document.pop("manifest_payload_sha256", None)
    if claimed != fingerprint(document):
        raise RenderError(f"render manifest fingerprint mismatch: {path}")
    if expected is not None and document.get("inputs") != expected:
        raise RenderError(f"render inputs changed: {path}")
    records = document.get("renders")
    if not isinstance(records, list) or not records:
        raise RenderError(f"render manifest contains no images: {path}")
    for record in records:
        current = artifact(Path(record["artifact"]["path"]))
        if current != record["artifact"]:
            raise RenderError(f"render artifact changed: {current['path']}")
    for record in document.get("videos", []):
        current = artifact(Path(record["artifact"]["path"]))
        if current != record["artifact"]:
            raise RenderError(f"render video changed: {current['path']}")
    document["manifest_payload_sha256"] = claimed
    return document


def _publish_manifest(path: Path, document: dict[str, Any]) -> None:
    payload = dict(document)
    payload["manifest_payload_sha256"] = fingerprint(payload)
    encoded = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8")
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
        0o444,
    )
    try:
        view = memoryview(encoded)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise RenderError(f"short manifest write: {path}")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@torch.no_grad()
def _apply_neutral_motion(gaussians: Any, path: Path) -> dict[str, float]:
    copied: dict[str, float] = {}
    with np.load(path, allow_pickle=False) as values:
        for field in EXACT_MOTION_FIELDS:
            if field not in gaussians.flame_param:
                raise RenderError(f"Gaussian model omits FLAME field: {field}")
            target = gaussians.flame_param[field][0]
            value = torch.from_numpy(values[field]).to(device=target.device, dtype=target.dtype)
            if value.ndim == target.ndim + 1 and value.shape[0] == 1:
                value = value[0]
            if value.shape != target.shape:
                raise RenderError(
                    f"neutral {field} shape mismatch: {tuple(value.shape)} != {tuple(target.shape)}"
                )
            target.copy_(value)
            copied[field] = float(value.abs().max().item())
    if "dynamic_offset" in gaussians.flame_param:
        gaussians.flame_param["dynamic_offset"][0].zero_()
        copied["dynamic_offset"] = 0.0
    gaussians.flame_param_orig = {
        key: value.detach().clone() for key, value in gaussians.flame_param.items()
    }
    gaussians.select_mesh_by_timestep(0)
    if any(value != 0.0 for value in copied.values()):
        raise RenderError(f"neutral motion is not exactly zero: {copied}")
    return copied


@torch.no_grad()
def _zero_dynamic_offsets(gaussians: Any, frame_count: int) -> None:
    if "dynamic_offset" in gaussians.flame_param:
        gaussians.flame_param["dynamic_offset"][:frame_count].zero_()
        gaussians.flame_param_orig = {
            key: value.detach().clone() for key, value in gaussians.flame_param.items()
        }
        gaussians.select_mesh_by_timestep(0)


def _make_video(frame_dir: Path, output: Path, fps: int) -> None:
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ffmpeg = "ffmpeg"
    subprocess.run(
        [
            ffmpeg, "-y", "-framerate", str(fps), "-pattern_type", "glob",
            "-i", str(frame_dir / "*.png"), "-c:v", "libx264", "-preset", "slow",
            "-crf", "14", "-pix_fmt", "yuv420p", str(output),
        ],
        check=True,
        stdin=subprocess.DEVNULL,
    )


def load_edited_model(case: EvaluationCase, output: Path, scope: str):
    load_args = SimpleNamespace(
        source_path=str(case.optimization.inputs.source_scene),
        out_dir=str(output),
        checkpoint=str(case.optimization.paths.final_checkpoint),
        vhap_param=(
            str(case.optimization.inputs.target_param)
            if getattr(
                case.optimization.recipe, "target_mesh_refinement_enabled", True
            )
            else ""
        ),
        vhap_template_mesh="",
        flame_motion_source_dir=(str(case.animation_motion_dir) if scope == "animation" else ""),
        flame_motion_fields=",".join(EXACT_MOTION_FIELDS),
    )
    return load_gaussian_model(load_args)


@torch.no_grad()
def render_case(
    *,
    case_key: str,
    run_id: str,
    scope: str,
    save_video: bool = False,
    video_fps: int = 25,
    recipe_id: str = FULL_RECIPE_ID,
) -> Path:
    if scope not in {"neutral", "animation"}:
        raise RenderError("scope must be neutral or animation")
    case = load_evaluation_case(
        case_key=case_key, run_id=run_id, recipe_id=recipe_id
    )
    output = case.output_root / scope
    manifest_path = output / "render_manifest.json"
    inputs = expected_inputs(case, scope, save_video)
    if manifest_path.is_file():
        verify_render_manifest(manifest_path, inputs)
        print(f"[EMMA-RENDER] scope={scope} status=verified-skip manifest={manifest_path}")
        return manifest_path
    if output.exists():
        leftovers = [path for path in output.rglob("*") if path.is_file()]
        if leftovers:
            raise RenderError(f"unreceipted render outputs exist: {leftovers[:3]}")
    output.mkdir(parents=True, exist_ok=True)

    gaussians, scene = load_edited_model(case, output, scope)
    install_minicam(MiniCam)
    reference_camera = pick_reference_scene_camera(scene, 0)
    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    background = torch.tensor([1.0, 1.0, 1.0], device="cuda")

    if scope == "neutral":
        cameras = case.neutral_cameras
        timesteps = [0]
        motion_verification: dict[str, Any] = _apply_neutral_motion(gaussians, case.neutral_motion)
    else:
        cameras = case.animation_cameras
        timesteps = list(range(case.animation_frame_count))
        _zero_dynamic_offsets(gaussians, case.animation_frame_count)
        motion_verification = {
            "fields": list(EXACT_MOTION_FIELDS),
            "source": str(case.animation_motion_dir),
            "dynamic_offset": "zero",
            "full_sequence_frames": case.animation_frame_count,
            "rendered_frames": case.animation_frame_count,
        }

    render_records: list[dict[str, Any]] = []
    video_records: list[dict[str, Any]] = []
    for camera_record in cameras:
        camera = build_minicam_from_transforms_frame(camera_record.frame, reference_camera)
        frame_dir = (
            output / "views"
            if scope == "neutral"
            else output / "views" / camera_record.name / "renders"
        )
        frame_dir.mkdir(parents=True, exist_ok=True)
        for frame_order, timestep in enumerate(timesteps):
            gaussians.select_mesh_by_timestep(timestep)
            image = render(camera, gaussians, pipe, background)["render"].detach().float().cpu().clamp(0, 1)
            path = (
                frame_dir / f"{camera_record.name}.png"
                if scope == "neutral"
                else frame_dir / f"{frame_order:05d}_t{timestep:05d}.png"
            )
            save_image(image, path)
            render_records.append(
                {
                    "scope": scope,
                    "camera_name": camera_record.name,
                    "novel_index": camera_record.novel_index,
                    "row": camera_record.row,
                    "cell": camera_record.cell,
                    "camera_index": camera_record.camera_index,
                    "frame_order": frame_order,
                    "timestep": timestep,
                    "artifact": artifact(path),
                }
            )
        if scope == "animation" and save_video:
            video_path = frame_dir.parent / "renders_hq.mp4"
            _make_video(frame_dir, video_path, video_fps)
            video_records.append({"camera_name": camera_record.name, "artifact": artifact(video_path)})
        print(f"[EMMA-RENDER] scope={scope} camera={camera_record.name} frames={len(timesteps)}", flush=True)

    _publish_manifest(
        manifest_path,
        {
            "schema_version": 1,
            "kind": "emms.novel-view-render-set",
            "protocol_id": case.protocol["protocol_id"],
            "identity": case.optimization.plan.case.identity,
            "style": case.optimization.plan.case.style,
            "variant": case.optimization.plan.case.variant,
            "scope": scope,
            "test_sequence": case.animation_sequence if scope == "animation" else None,
            "camera_names": [record.name for record in cameras],
            "camera_count": len(cameras),
            "frames_per_camera": len(timesteps),
            "render_count": len(render_records),
            "official_full_sequence": True,
            "motion_verification": motion_verification,
            "inputs": inputs,
            "renders": render_records,
            "videos": video_records,
            "legacy_paths_opened": 0,
            "network_fallback": False,
        },
    )
    return manifest_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, dest="case_key")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--recipe-id", default=FULL_RECIPE_ID)
    parser.add_argument("--scope", choices=("neutral", "animation"), required=True)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--video-fps", type=int, default=25)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = render_case(
        case_key=args.case_key,
        run_id=args.run_id,
        scope=args.scope,
        save_video=args.save_video,
        video_fps=args.video_fps,
        recipe_id=args.recipe_id,
    )
    print(f"[EMMA-RENDER-OK] manifest={manifest}")


if __name__ == "__main__":
    main()


__all__ = ["RenderError", "expected_inputs", "render_case", "verify_render_manifest"]
