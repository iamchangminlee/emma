"""Compute the frozen neutral-state Gaussian Chamfer Distance diagnostic."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from emma.evaluation.gcd_metric import compute_gcd
from emma.evaluation.model_loader import load_gaussian_model
from emma.evaluation.provenance import (
    checkpoint_loader_provenance,
    flame_identity_provenance,
    gcd_metric_provenance,
    model_loader_provenance,
)
from emma.evaluation.protocol import EvaluationCase, load_evaluation_case
from emma.optimization.paper_recipe import FULL_RECIPE_ID, execution_cache_run_id
from emma.evaluation.render import _apply_neutral_motion, artifact
from emma.paths import EMMS_CACHE_ROOT
from emma.runtime.profile import fingerprint


class GcdError(RuntimeError):
    """Raised when the frozen GCD diagnostic cannot be reproduced."""


def verify_gcd_contract(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise GcdError(f"missing or unsafe GCD contract: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    claimed = document.pop("manifest_payload_sha256", None)
    if claimed != fingerprint(document):
        raise GcdError(f"GCD contract fingerprint mismatch: {path}")
    if document.get("role") != "geometry edit magnitude diagnostic; not a quality score":
        raise GcdError("GCD semantic role changed")
    if document.get("numerical_core") != gcd_metric_provenance():
        raise GcdError("GCD numerical core changed")
    if document.get("checkpoint_loader") != checkpoint_loader_provenance():
        raise GcdError("GCD checkpoint loader changed")
    if document.get("flame_identity") != flame_identity_provenance():
        raise GcdError("GCD FLAME identity implementation changed")
    if document.get("model_loader") != model_loader_provenance():
        raise GcdError("GCD model loader changed")
    document["manifest_payload_sha256"] = claimed
    return document


def _load_model(case: EvaluationCase, checkpoint: Path, out_dir: Path, target_shape: Path | None):
    out_dir.mkdir(parents=True, exist_ok=True)
    return load_gaussian_model(
        SimpleNamespace(
            checkpoint=str(checkpoint),
            source_path=str(case.optimization.inputs.source_scene),
            out_dir=str(out_dir),
            vhap_param=str(target_shape) if target_shape else "",
            vhap_template_mesh="",
            flame_motion_source_dir="",
            flame_motion_fields="",
        )
    )


def _centers_and_weights(gaussians: Any, threshold: float):
    import torch

    gaussians.select_mesh_by_timestep(0)
    xyz = gaussians.get_xyz.detach().float().cpu()
    opacity = gaussians.get_opacity.detach().reshape(-1).float().cpu()
    valid = torch.isfinite(xyz).all(dim=1) & torch.isfinite(opacity) & (opacity > threshold)
    if not bool(valid.any()):
        raise GcdError("checkpoint has no valid Gaussians after opacity filtering")
    return xyz[valid].contiguous(), opacity[valid].contiguous(), int(valid.sum().item())


def compute_neutral_gcd(
    *,
    case_key: str,
    run_id: str,
    opacity_threshold: float = 0.01,
    chunk_size: int = 2048,
    recipe_id: str = FULL_RECIPE_ID,
) -> Path:
    import torch

    if not 0.0 <= opacity_threshold < 1.0:
        raise GcdError("opacity_threshold must be in [0, 1)")
    if chunk_size <= 0:
        raise GcdError("chunk_size must be positive")
    case = load_evaluation_case(
        case_key=case_key, run_id=run_id, recipe_id=recipe_id
    )
    output = case.optimization.plan.evaluation_root / "metrics" / "gcd"
    json_path = output / "gcd.json"
    csv_path = output / "gcd.csv"
    if json_path.exists() or csv_path.exists():
        raise GcdError(f"GCD output already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    cache = (
        EMMS_CACHE_ROOT
        / execution_cache_run_id(run_id, recipe_id)
        / "evaluation"
        / "gcd"
    )
    source_gaussians, source_scene = _load_model(
        case, case.optimization.inputs.checkpoint, cache / "source", None
    )
    source_motion = _apply_neutral_motion(source_gaussians, case.neutral_motion)
    source_xyz, source_weight, source_valid = _centers_and_weights(
        source_gaussians, opacity_threshold
    )
    del source_gaussians, source_scene
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    edited_gaussians, edited_scene = _load_model(
        case,
        case.optimization.paths.final_checkpoint,
        cache / "edited",
        (
            case.optimization.inputs.target_param
            if getattr(
                case.optimization.recipe, "target_mesh_refinement_enabled", True
            )
            else None
        ),
    )
    edited_motion = _apply_neutral_motion(edited_gaussians, case.neutral_motion)
    edited_xyz, edited_weight, edited_valid = _centers_and_weights(
        edited_gaussians, opacity_threshold
    )
    values = compute_gcd(
        source_xyz,
        source_weight,
        edited_xyz,
        edited_weight,
        chunk_size,
        torch.device("cpu"),
        backend="kdtree",
    )
    row = {
        "variant": case.optimization.recipe.ablation,
        "gcd": values["gcd"],
        "source_to_edited": values["source_to_edited"],
        "edited_to_source": values["edited_to_source"],
        "d_head": values["d_head"],
        "source_count_valid": source_valid,
        "edited_count_valid": edited_valid,
        "opacity_threshold": opacity_threshold,
        "timestep": 0,
    }
    payload = {
        "schema_version": 1,
        "kind": "emms.neutral-gcd",
        "protocol": "emms_headonly_neutral_gcd_v1",
        "identity": case.optimization.plan.case.identity,
        "style": case.optimization.plan.case.style,
        "variant": case.optimization.plan.case.variant,
        "definition": (
            "opacity-weighted symmetric nearest-neighbor distance between source and edited "
            "mesh-bound get_xyz centers, normalized by source head bounding-box diagonal"
        ),
        "role": "geometry edit magnitude diagnostic; not a quality score",
        "numerical_core": gcd_metric_provenance(),
        "checkpoint_loader": checkpoint_loader_provenance(),
        "flame_identity": flame_identity_provenance(),
        "model_loader": model_loader_provenance(),
        "motion": "all six FLAME motion fields exactly zero; dynamic_offset zero",
        "source": {
            "checkpoint": artifact(case.optimization.inputs.checkpoint),
            "neutral_motion_verification": source_motion,
        },
        "edited": {
            "checkpoint": artifact(case.optimization.paths.final_checkpoint),
            "target_shape": (
                artifact(case.optimization.inputs.target_param)
                if getattr(
                    case.optimization.recipe,
                    "target_mesh_refinement_enabled",
                    True,
                )
                else None
            ),
            "source_supporting_mesh_retained": (
                not getattr(
                    case.optimization.recipe,
                    "target_mesh_refinement_enabled",
                    True,
                )
            ),
            "neutral_motion_verification": edited_motion,
        },
        "backend": "scipy.cKDTree",
        "row": row,
        "legacy_paths_opened": 0,
        "network_fallback": False,
    }
    payload["manifest_payload_sha256"] = fingerprint(payload)
    json_path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    verify_gcd_contract(json_path)
    print(
        f"[EMMA-GCD] gcd={row['gcd']:.8f} source_to_edited={row['source_to_edited']:.8f} "
        f"edited_to_source={row['edited_to_source']:.8f} counts={source_valid}/{edited_valid}",
        flush=True,
    )
    del edited_gaussians, edited_scene
    return json_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, dest="case_key")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--recipe-id", default=FULL_RECIPE_ID)
    parser.add_argument("--opacity-threshold", type=float, default=0.01)
    parser.add_argument("--chunk-size", type=int, default=2048)
    args = parser.parse_args()
    path = compute_neutral_gcd(
        case_key=args.case_key,
        run_id=args.run_id,
        opacity_threshold=args.opacity_threshold,
        chunk_size=args.chunk_size,
        recipe_id=args.recipe_id,
    )
    print(f"[EMMA-GCD-OK] contract={path}")


if __name__ == "__main__":
    main()


__all__ = ["GcdError", "compute_neutral_gcd", "verify_gcd_contract"]
