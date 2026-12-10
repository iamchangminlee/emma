"""Qualified CLI orchestration for source-avatar map assets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from emma.algorithms.editability.source.material_labels import MATERIAL_LABEL_MODE


def main() -> None:
    parser = argparse.ArgumentParser(description="Build source-avatar material labels and distribution priors from a human 3DGS checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-path", required=True)
    parser.add_argument("--material-dir", required=True)
    parser.add_argument("--distribution-dir", required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--source-material-dir", default="", help="Optional full, unpruned per-Gaussian material label directory.")
    parser.add_argument("--prune-mask", default="", help="Optional prune mask used to row-select --source-material-dir for a pruned checkpoint.")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    material_dir = Path(args.material_dir)
    distribution_dir = Path(args.distribution_dir)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if not Path(args.source_path).exists():
        raise FileNotFoundError(args.source_path)

    summary_path = material_dir / "summary.json"
    material_ready = (
        (material_dir / "gaussian_material_label.npy").exists()
        and (material_dir / "gaussian_fine_flame_label.npy").exists()
        and summary_path.exists()
    )
    if material_ready:
        try:
            material_ready = json.loads(summary_path.read_text(encoding="utf-8")).get("label_mode") == MATERIAL_LABEL_MODE
        except (OSError, json.JSONDecodeError):
            material_ready = False

    distribution_ready = all((distribution_dir / name).exists() for name in (
        "source_distribution_weight.npy",
        "source_opacity.npy",
        "source_log_scale_axes.npy",
        "source_xyz_face_residual.npy",
    ))
    remap_paths_available = bool(args.source_material_dir) and bool(args.prune_mask) and Path(args.source_material_dir).exists() and Path(args.prune_mask).exists()
    remap_available = False
    if remap_paths_available:
        try:
            source_summary = json.loads((Path(args.source_material_dir) / "summary.json").read_text(encoding="utf-8"))
            source_label_mode = source_summary.get("label_mode", "")
        except (OSError, json.JSONDecodeError):
            source_label_mode = ""
        remap_available = source_label_mode == MATERIAL_LABEL_MODE
        if not remap_available:
            print(f"[WARN] Ignoring incompatible legacy material remap: mode={source_label_mode or 'missing'}")
    if args.force or not material_ready:
        if remap_available:
            print(f"[INFO] Remapping material labels from full source labels: {material_dir}")
            remap_material_labels_from_prune(Path(args.source_material_dir), Path(args.prune_mask), checkpoint, args.source_path, material_dir)
        else:
            print(f"[INFO] Building material labels: {material_dir}")
            build_material_labels(checkpoint, args.source_path, material_dir)
    else:
        print(f"[INFO] Reusing material labels: {material_dir}")
    if args.force or not distribution_ready:
        print(f"[INFO] Building human distribution prior: {distribution_dir}")
        build_distribution_prior(checkpoint, distribution_dir)
    else:
        print(f"[INFO] Reusing human distribution prior: {distribution_dir}")


__all__ = ["main"]
