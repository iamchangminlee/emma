"""Render the source avatar under the exact edited-image camera and motion protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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
    flame_motion_provenance,
    gaussian_rgb_renderer_provenance,
    minicam_provenance,
    model_loader_provenance,
)
from emma.evaluation.protocol import EXACT_MOTION_FIELDS, EvaluationCase, load_evaluation_case
from emma.optimization.paper_recipe import FULL_RECIPE_ID
from emma.evaluation.render import (
    _apply_neutral_motion,
    _publish_manifest,
    _source_scene_transforms,
    _zero_dynamic_offsets,
    artifact,
    fileset_artifact,
    verify_render_manifest,
)


def expected_source_inputs(case: EvaluationCase, scope: str) -> dict[str, Any]:
    return {
        "protocol": artifact(case.protocol_path),
        "protocol_sha256": case.protocol_sha256,
        "renderer": artifact(Path(__file__)),
        "gaussian_rgb_renderer": gaussian_rgb_renderer_provenance(),
        "camera_geometry": camera_geometry_provenance(),
        "checkpoint_loader": checkpoint_loader_provenance(),
        "flame_motion": (
            flame_motion_provenance() if scope == "animation" else None
        ),
        "model_loader": model_loader_provenance(),
        "minicam": minicam_provenance(),
        "camera_manifest": artifact(case.camera_manifest),
        "camera_transforms": artifact(case.camera_transforms),
        "checkpoint": artifact(case.optimization.inputs.checkpoint),
        "source_scene": str(case.optimization.inputs.source_scene.resolve(strict=True)),
        "source_scene_transforms": _source_scene_transforms(case.optimization.inputs.source_scene),
        "target_shape": None,
        "scope": scope,
        "identity": case.optimization.plan.case.identity,
        "test_sequence": case.animation_sequence if scope == "animation" else None,
        "neutral_motion": artifact(case.neutral_motion) if scope == "neutral" else None,
        "animation_motion": (
            fileset_artifact(sorted(case.animation_motion_dir.glob("*.npz")), case.animation_motion_dir)
            if scope == "animation"
            else None
        ),
    }


@torch.no_grad()
def render_source_case(
    *,
    case_key: str,
    run_id: str,
    scope: str,
    recipe_id: str = FULL_RECIPE_ID,
) -> Path:
    if scope not in {"neutral", "animation"}:
        raise ValueError("scope must be neutral or animation")
    case = load_evaluation_case(
        case_key=case_key, run_id=run_id, recipe_id=recipe_id
    )
    output = case.optimization.plan.evaluation_root / "source_reference" / scope
    manifest_path = output / "render_manifest.json"
    inputs = expected_source_inputs(case, scope)
    if manifest_path.is_file():
        verify_render_manifest(manifest_path, inputs)
        print(f"[EMMA-SOURCE-RENDER] scope={scope} status=verified-skip")
        return manifest_path
    if output.exists() and any(path.is_file() for path in output.rglob("*")):
        raise RuntimeError(f"unreceipted source-render outputs exist: {output}")
    output.mkdir(parents=True, exist_ok=True)

    gaussians, scene = load_gaussian_model(
        SimpleNamespace(
            source_path=str(case.optimization.inputs.source_scene),
            out_dir=str(output),
            checkpoint=str(case.optimization.inputs.checkpoint),
            vhap_param="",
            vhap_template_mesh="",
            flame_motion_source_dir=(
                str(case.animation_motion_dir) if scope == "animation" else ""
            ),
            flame_motion_fields=",".join(EXACT_MOTION_FIELDS),
        )
    )
    install_minicam(MiniCam)
    reference_camera = pick_reference_scene_camera(scene, 0)
    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    background = torch.tensor([1.0, 1.0, 1.0], device="cuda")
    if scope == "neutral":
        cameras = case.neutral_cameras
        timesteps = [0]
        motion: dict[str, Any] = _apply_neutral_motion(gaussians, case.neutral_motion)
    else:
        cameras = case.animation_cameras
        timesteps = list(range(case.animation_frame_count))
        _zero_dynamic_offsets(gaussians, case.animation_frame_count)
        motion = {
            "fields": list(EXACT_MOTION_FIELDS),
            "source": str(case.animation_motion_dir),
            "dynamic_offset": "zero",
            "full_sequence_frames": case.animation_frame_count,
            "rendered_frames": case.animation_frame_count,
        }
    records: list[dict[str, Any]] = []
    for camera_record in cameras:
        camera = build_minicam_from_transforms_frame(camera_record.frame, reference_camera)
        frame_dir = (
            output / "views"
            if scope == "neutral"
            else output / "views" / camera_record.name / "renders"
        )
        frame_dir.mkdir(parents=True, exist_ok=True)
        for order, timestep in enumerate(timesteps):
            gaussians.select_mesh_by_timestep(timestep)
            image = render(camera, gaussians, pipe, background)["render"].detach().float().cpu().clamp(0, 1)
            path = (
                frame_dir / f"{camera_record.name}.png"
                if scope == "neutral"
                else frame_dir / f"{order:05d}_t{timestep:05d}.png"
            )
            save_image(image, path)
            records.append(
                {
                    "scope": scope,
                    "camera_name": camera_record.name,
                    "novel_index": camera_record.novel_index,
                    "row": camera_record.row,
                    "cell": camera_record.cell,
                    "camera_index": camera_record.camera_index,
                    "frame_order": order,
                    "timestep": timestep,
                    "artifact": artifact(path),
                }
            )
        print(
            f"[EMMA-SOURCE-RENDER] scope={scope} camera={camera_record.name} frames={len(timesteps)}",
            flush=True,
        )
    _publish_manifest(
        manifest_path,
        {
            "schema_version": 1,
            "kind": "emms.source-reference-render-set",
            "protocol_id": case.protocol["protocol_id"],
            "identity": case.optimization.plan.case.identity,
            "role": "source",
            "scope": scope,
            "test_sequence": case.animation_sequence if scope == "animation" else None,
            "camera_names": [record.name for record in cameras],
            "camera_count": len(cameras),
            "frames_per_camera": len(timesteps),
            "render_count": len(records),
            "official_full_sequence": True,
            "motion_verification": motion,
            "inputs": inputs,
            "renders": records,
            "videos": [],
            "legacy_paths_opened": 0,
            "network_fallback": False,
        },
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, dest="case_key")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--recipe-id", default=FULL_RECIPE_ID)
    parser.add_argument("--scope", required=True, choices=("neutral", "animation"))
    args = parser.parse_args()
    print(
        "[EMMA-SOURCE-RENDER-OK] manifest="
        f"{render_source_case(case_key=args.case_key, run_id=args.run_id, scope=args.scope, recipe_id=args.recipe_id)}"
    )


if __name__ == "__main__":
    main()


__all__ = ["expected_source_inputs", "render_source_case"]
