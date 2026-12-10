"""Compute full-model target-mesh Coverage on frozen animation novel views."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from emma.algorithms.canonical_mvc_alpha_render import render_gaussian_alpha_map
from emma.algorithms.canonical_mvc_textured_mesh_loader import (
    CanonicalMVCTexturedMesh,
    canonical_mvc_load_textured_obj,
)
from emma.evaluation.camera_geometry import (
    build_minicam_from_transforms_frame,
    install_minicam,
    pick_reference_scene_camera,
)
from emma.evaluation.model_loader import load_gaussian_model
from emma.evaluation.minicam import MiniCam
from emma.evaluation.provenance import (
    camera_geometry_provenance,
    checkpoint_loader_provenance,
    coverage_primitives_provenance,
    flame_identity_provenance,
    flame_motion_provenance,
    minicam_provenance,
    model_loader_provenance,
    textured_mesh_renderer_provenance,
)
from emma.evaluation.protocol import EXACT_MOTION_FIELDS, load_evaluation_case
from emma.optimization.paper_recipe import FULL_RECIPE_ID, execution_cache_run_id
from emma.evaluation.render import _zero_dynamic_offsets, artifact
from emma.evaluation.textured_mesh_renderer import Renderer as TexturedMeshRenderer
from emma.paths import EMMS_CACHE_ROOT
from emma.runtime.profile import fingerprint


class CoverageError(RuntimeError):
    """Raised when the frozen Coverage diagnostic cannot be reproduced."""


def _summary(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if not array.size or not np.isfinite(array).all():
        raise CoverageError("coverage inventory is empty or non-finite")
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def verify_coverage_contract(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise CoverageError(f"missing or unsafe Coverage contract: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    claimed = document.pop("manifest_payload_sha256", None)
    if claimed != fingerprint(document):
        raise CoverageError(f"Coverage contract fingerprint mismatch: {path}")
    if document.get("definition") != "sum(A_target_mesh * A_gaussian) / sum(A_target_mesh)":
        raise CoverageError("Coverage definition changed")
    expected_sources = {
        "camera_geometry": camera_geometry_provenance(),
        "coverage_primitives": coverage_primitives_provenance(),
        "checkpoint_loader": checkpoint_loader_provenance(),
        "flame_identity": flame_identity_provenance(),
        "flame_motion": flame_motion_provenance(),
        "model_loader": model_loader_provenance(),
        "minicam": minicam_provenance(),
        "textured_mesh_renderer": textured_mesh_renderer_provenance(),
    }
    for name, expected in expected_sources.items():
        if document.get(name) != expected:
            raise CoverageError(f"Coverage {name} implementation changed")
    for name in ("coverage", "rows"):
        current = artifact(Path(document["artifacts"][name]["path"]))
        if current != document["artifacts"][name]:
            raise CoverageError(f"Coverage artifact changed: {current['path']}")
    document["manifest_payload_sha256"] = claimed
    return document


@torch.no_grad()
def _render_mesh_alpha(renderer: Any, faces: Any, driver: Any, camera: Any) -> torch.Tensor:
    vertices = driver.verts
    if vertices.ndim == 3:
        vertices = vertices[0]
    mesh = CanonicalMVCTexturedMesh(v=vertices, f=faces).auto_normal()
    height = int(camera.image_height)
    width = int(camera.image_width)
    render_h = ((height + 7) // 8) * 8
    render_w = ((width + 7) // 8) * 8
    mvp = camera.full_proj_transform.T[None].to(device=vertices.device, dtype=torch.float32)
    package = renderer(
        mesh,
        mvp,
        h=render_h,
        w=render_w,
        spp=1,
        bg_color=None,
        shading_mode="albedo",
    )
    return package["alpha"][:, :height, :width].permute(0, 3, 1, 2)[0].float().clamp(0, 1)


@torch.no_grad()
def compute_animation_coverage(
    *, case_key: str, run_id: str, recipe_id: str = FULL_RECIPE_ID
) -> Path:
    case = load_evaluation_case(
        case_key=case_key, run_id=run_id, recipe_id=recipe_id
    )
    coverage_primitives = coverage_primitives_provenance()
    checkpoint_loader = checkpoint_loader_provenance()
    flame_identity = flame_identity_provenance()
    flame_motion = flame_motion_provenance()
    model_loader = model_loader_provenance()
    minicam = minicam_provenance()
    textured_mesh_renderer = textured_mesh_renderer_provenance()
    output = (
        case.optimization.plan.evaluation_root
        / "metrics"
        / "coverage"
        / "animation"
        / case.optimization.recipe.ablation
    )
    contract_path = output / "coverage_contract.json"
    coverage_path = output / "coverage.json"
    rows_path = output / "coverage_rows.csv"
    if any(path.exists() for path in (contract_path, coverage_path, rows_path)):
        raise CoverageError(f"Coverage outputs already exist: {output}")
    output.mkdir(parents=True, exist_ok=True)
    cache = (
        EMMS_CACHE_ROOT
        / execution_cache_run_id(run_id, recipe_id)
        / "evaluation"
        / "coverage"
    )
    cache.mkdir(parents=True, exist_ok=True)
    gaussians, scene = load_gaussian_model(
        SimpleNamespace(
            checkpoint=str(case.optimization.paths.final_checkpoint),
            source_path=str(case.optimization.inputs.source_scene),
            out_dir=str(cache),
            vhap_param=str(case.optimization.inputs.target_param),
            vhap_template_mesh="",
            flame_motion_source_dir=str(case.animation_motion_dir),
            flame_motion_fields=",".join(EXACT_MOTION_FIELDS),
        )
    )
    install_minicam(MiniCam)
    camera_geometry_artifacts = camera_geometry_provenance()
    _zero_dynamic_offsets(gaussians, case.animation_frame_count)
    reference_camera = pick_reference_scene_camera(scene, 0)
    cameras = {
        record.name: build_minicam_from_transforms_frame(record.frame, reference_camera)
        for record in case.animation_cameras
    }
    faces = canonical_mvc_load_textured_obj(
        case.optimization.inputs.target_obj, device="cuda"
    ).f
    mesh_renderer = TexturedMeshRenderer()
    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    rows: list[dict[str, Any]] = []
    numerator = 0.0
    denominator = 0.0
    for camera_record in case.animation_cameras:
        camera = cameras[camera_record.name]
        for order, timestep in enumerate(range(case.animation_frame_count)):
            gaussians.select_mesh_by_timestep(timestep)
            # Preserve the historical fast suite's FP16 target-alpha cache precision.
            mesh_alpha = (
                _render_mesh_alpha(mesh_renderer, faces, gaussians, camera)
                .detach()
                .cpu()
                .to(torch.float16)
                .to(device="cuda", dtype=torch.float32)
            )
            gaussian_alpha = render_gaussian_alpha_map(gaussians, camera, pipe).float().clamp(0, 1)
            mesh_area = mesh_alpha.sum()
            if float(mesh_area) <= 0:
                raise CoverageError("target mesh alpha has zero area")
            overlap = (mesh_alpha * gaussian_alpha).sum()
            coverage = float(overlap / mesh_area)
            row = {
                "variant": case.optimization.recipe.ablation,
                "scope": "animation",
                "camera_name": camera_record.name,
                "novel_index": camera_record.novel_index,
                "frame_order": order,
                "timestep": timestep,
                "coverage": coverage,
                "coverage_deficit": 1.0 - coverage,
                "mesh_area": float(mesh_area),
                "gaussian_alpha_on_mesh": float(overlap),
            }
            rows.append(row)
            numerator += row["gaussian_alpha_on_mesh"]
            denominator += row["mesh_area"]
        print(
            f"[EMMA-COVERAGE] camera={camera_record.name} frames={case.animation_frame_count}",
            flush=True,
        )
    summary = {
        "coverage": _summary([row["coverage"] for row in rows]),
        "coverage_deficit": _summary([row["coverage_deficit"] for row in rows]),
        "pooled_coverage": numerator / denominator,
        "pooled_coverage_deficit": 1.0 - numerator / denominator,
        "per_camera": {
            record.name: _summary(
                [row["coverage"] for row in rows if row["camera_name"] == record.name]
            )
            for record in case.animation_cameras
        },
    }
    payload = {
        "schema_version": 1,
        "kind": "emms.animation-coverage",
        "protocol": "emms_headonly_novel_target_coverage_v1",
        "identity": case.optimization.plan.case.identity,
        "style": case.optimization.plan.case.style,
        "variant": case.optimization.plan.case.variant,
        "test_sequence": case.animation_sequence,
        "definition": "sum(A_target_mesh * A_gaussian) / sum(A_target_mesh)",
        "target_policy": "shared target textured FLAME mesh",
        "target_alpha_precision": "float16 cache-equivalent",
        "camera_names": [record.name for record in case.animation_cameras],
        "timesteps": list(range(case.animation_frame_count)),
        "num_views": len(rows),
        "official_full_sequence": True,
        "checkpoint": artifact(case.optimization.paths.final_checkpoint),
        "target_vhap_param": artifact(case.optimization.inputs.target_param),
        "target_textured_mesh_obj": artifact(case.optimization.inputs.target_obj),
        "camera_geometry": camera_geometry_artifacts,
        "coverage_primitives": coverage_primitives,
        "checkpoint_loader": checkpoint_loader,
        "flame_identity": flame_identity,
        "flame_motion": flame_motion,
        "model_loader": model_loader,
        "minicam": minicam,
        "textured_mesh_renderer": textured_mesh_renderer,
        "summary": summary,
        "per_view": rows,
        "diagnostic_png_io": "omitted; does not participate in Coverage",
        "legacy_paths_opened": 0,
        "network_fallback": False,
    }
    payload["manifest_payload_sha256"] = fingerprint(payload)
    coverage_path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    with rows_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    contract = {
        "schema_version": 1,
        "kind": "emms.animation-coverage-contract",
        "definition": payload["definition"],
        "camera_geometry": camera_geometry_artifacts,
        "coverage_primitives": coverage_primitives,
        "checkpoint_loader": checkpoint_loader,
        "flame_identity": flame_identity,
        "flame_motion": flame_motion,
        "model_loader": model_loader,
        "minicam": minicam,
        "textured_mesh_renderer": textured_mesh_renderer,
        "summary": summary,
        "artifacts": {"coverage": artifact(coverage_path), "rows": artifact(rows_path)},
        "legacy_paths_opened": 0,
        "network_fallback": False,
    }
    contract["manifest_payload_sha256"] = fingerprint(contract)
    contract_path.write_text(json.dumps(contract, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    verify_coverage_contract(contract_path)
    print(
        f"[EMMA-COVERAGE] mean={summary['coverage']['mean']:.8f} "
        f"pooled={summary['pooled_coverage']:.8f}",
        flush=True,
    )
    return contract_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, dest="case_key")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--recipe-id", default=FULL_RECIPE_ID)
    args = parser.parse_args()
    print(
        "[EMMA-COVERAGE-OK] contract="
        f"{compute_animation_coverage(case_key=args.case_key, run_id=args.run_id, recipe_id=args.recipe_id)}"
    )


if __name__ == "__main__":
    main()


__all__ = ["CoverageError", "compute_animation_coverage", "verify_coverage_contract"]
