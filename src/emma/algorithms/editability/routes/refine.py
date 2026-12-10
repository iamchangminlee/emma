"""Qualified action-route refinement stage functions."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from emma.paths import EMMS_DEPENDENCY_SOURCE_ROOT


def load1(path: Path, n: int, default: float = 0.0, *, strict: bool = False) -> np.ndarray:
    out = np.full((n,), float(default), np.float32)
    if path.exists():
        src = np.load(path).astype(np.float32).reshape(-1)
        if strict and src.size != n:
            raise RuntimeError(f"Per-Gaussian map length mismatch: {path}: {src.size} != {n}")
        out[: min(n, src.size)] = src[: min(n, src.size)]
    return np.clip(out, 0.0, 1.0)


def load_rgb(path: Path, n: int, *, strict: bool = False) -> np.ndarray:
    src = np.load(path).astype(np.float32).reshape(-1, 3)
    if strict and src.shape[0] != n:
        raise RuntimeError(f"Per-Gaussian RGB length mismatch: {path}: {src.shape[0]} != {n}")
    out = np.ones((n, 3), np.float32)
    out[: min(n, src.shape[0])] = src[: min(n, src.shape[0])]
    return np.clip(out, 0.0, 1.0)


def save_sheet(path: Path, maps: dict[str, np.ndarray], rgbs: dict[str, np.ndarray]) -> None:
    tiles: list[tuple[str, Image.Image]] = []
    for name, arr in maps.items():
        a = np.clip(np.asarray(arr, np.float32).reshape(-1), 0.0, 1.0)
        side = int(np.ceil(np.sqrt(a.size)))
        img = np.zeros((side * side,), np.float32)
        img[: a.size] = a
        im = Image.fromarray((img.reshape(side, side) * 255).astype(np.uint8), "L").convert("RGB")
        tiles.append((name, im.resize((260, 260))))
    for name, arr in rgbs.items():
        a = np.clip(np.asarray(arr, np.float32).reshape(-1, 3), 0.0, 1.0)
        side = int(np.ceil(np.sqrt(a.shape[0])))
        img = np.ones((side * side, 3), np.float32)
        img[: a.shape[0]] = a
        im = Image.fromarray((img.reshape(side, side, 3) * 255).astype(np.uint8), "RGB")
        tiles.append((name, im.resize((260, 260))))

    cols = 4
    label_h = 24
    rows = int(np.ceil(len(tiles) / cols))
    canvas = Image.new("RGB", (cols * 260, rows * (260 + label_h)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, (name, im) in enumerate(tiles):
        x = (i % cols) * 260
        y = (i // cols) * (260 + label_h)
        draw.text((x + 5, y + 5), name, fill=(0, 0, 0))
        canvas.paste(im, (x, y + label_h))
    canvas.save(path)


def stat(a: np.ndarray) -> dict[str, float]:
    x = np.asarray(a, np.float32).reshape(-1)
    return {
        "mean": float(x.mean()),
        "p50": float(np.percentile(x, 50)),
        "p90": float(np.percentile(x, 90)),
        "p99": float(np.percentile(x, 99)),
        "hi05": float((x > 0.5).mean()),
        "hi08": float((x > 0.8).mean()),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def front_hair_evidence(front_image: Path | None) -> dict[str, float]:
    if front_image is None or not front_image.exists():
        return {"hair_ratio": 1.0, "top_hair_ratio": 1.0, "valid": 0.0}
    rgb = np.asarray(Image.open(front_image).convert("RGB"), np.float32) / 255.0
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    fg = lum < 0.94
    # Generic visual hair evidence: dark pixels in the upper head band. This is
    # deliberately image-level, so it can detect bald/enlarged-forehead targets
    # without naming the character.
    top = yy < int(0.42 * h)
    center = (xx > int(0.15 * w)) & (xx < int(0.85 * w))
    hair = fg & top & center & ((lum < 0.30) | ((lum < 0.40) & (sat > 0.16)))
    denom = max(float((fg & top & center).sum()), 1.0)
    denom_all = max(float(fg.sum()), 1.0)
    return {
        "hair_ratio": float(hair.sum() / denom_all),
        "top_hair_ratio": float(hair.sum() / denom),
        "valid": 1.0,
    }


def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--in-route-dir", required=True)
    ap.add_argument("--material-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--full-count", type=int, required=True)
    ap.add_argument("--support-start", type=int, default=None)
    ap.add_argument("--target-hair-luma-threshold", type=float, default=0.28)
    ap.add_argument("--target-hair-sat-threshold", type=float, default=0.16)
    ap.add_argument("--hair-core-source-floor", type=float, default=0.95)
    ap.add_argument("--hair-converted-volume", type=float, default=0.55)
    ap.add_argument("--hair-converted-target", type=float, default=0.92)
    ap.add_argument("--mesh-rgb-floor", type=float, default=0.55, help=argparse.SUPPRESS)
    ap.add_argument("--editable-coverage-floor", type=float, default=0.35)
    ap.add_argument("--high-deform-coverage-floor", type=float, default=0.45)
    ap.add_argument("--hair-uncertain-coverage", type=float, default=0.60)
    ap.add_argument("--hair-keep-geom-max", type=float, default=0.32)
    ap.add_argument("--hair-keep-geom-strict", type=float, default=0.12)
    ap.add_argument(
        "--allow-high-deform-nonvisible-hair-keep",
        action="store_true",
        help=(
            "Legacy behavior: preserve source hair that is not visible in the "
            "front target evidence even when the target mesh deformation is high."
        ),
    )
    ap.add_argument("--hair-routing-mode", choices=["normal"], default="normal")
    ap.add_argument("--save-diagnostics", action="store_true", help="Save non-optimizer diagnostic route maps.")
    ap.add_argument(
        "--strict-source-lengths",
        action="store_true",
        help="Reject every existing per-Gaussian input whose first dimension differs from --full-count.",
    )
    ap.add_argument(
        "--disable-add-splat",
        action="store_true",
        help="Do not read, refine, copy, or emit add_splat/action_support routes.",
    )
    ap.add_argument("--front-image", default="")
    ap.add_argument("--target-hair-overlap-map", default="")
    ap.add_argument("--target-visible-map", default="")
    ap.add_argument(
        "--source-hair-map",
        default="",
        help=(
            "Optional legacy/core per-Gaussian source hair mask. Kept for audit compatibility."
        ),
    )
    ap.add_argument("--source-hair-candidate-map", default="")
    ap.add_argument("--source-hair-precision-map", default="")
    ap.add_argument("--hair-core-precision", type=float, default=0.70)
    ap.add_argument("--hair-boundary-precision", type=float, default=0.30)
    ap.add_argument("--hair-boundary-volume", type=float, default=0.62)
    ap.add_argument("--hair-spill-volume", type=float, default=0.42)
    args = ap.parse_args()
    return args


def _load_materials(material_dir, args, support_start, n):
    fine_path = material_dir / "gaussian_fine_flame_label.npy"
    mat_path = material_dir / "gaussian_material_label.npy"
    rgb_path = material_dir / "gaussian_dc_rgb.npy"
    for required in (fine_path, mat_path, rgb_path):
        if not required.exists():
            raise FileNotFoundError(f"Missing material label asset: {required}")
    fine0 = np.load(fine_path).astype(np.int64).reshape(-1)
    mat0 = np.load(mat_path).astype(np.int64).reshape(-1)
    rgb0 = np.load(rgb_path).astype(np.float32).reshape(-1, 3)
    if args.strict_source_lengths:
        expected_sizes = {
            "fine": fine0.size,
            "material": mat0.size,
            "rgb": rgb0.shape[0],
            "support_start": support_start,
        }
        wrong = {name: size for name, size in expected_sizes.items() if size != n}
        if wrong:
            raise RuntimeError(f"Source asset length mismatch for N={n}: {wrong}")
    base_count = min(n, support_start, fine0.size, mat0.size, rgb0.shape[0])
    if base_count <= 0:
        raise RuntimeError(
            f"Invalid material asset sizes: n={n}, support_start={support_start}, "
            f"fine={fine0.size}, material={mat0.size}, rgb={rgb0.shape[0]}"
        )
    if fine0.size < support_start or mat0.size < support_start or rgb0.shape[0] < support_start:
        print(
            f"[WARN] Material labels shorter than support_start; using base_count={base_count} "
            f"from {material_dir}"
        )

    fine = np.full((n,), -1, np.int64)
    mat = np.full((n,), -1, np.int64)
    rgb = np.zeros((n, 3), np.float32)
    fine[:base_count] = fine0[:base_count]
    mat[:base_count] = mat0[:base_count]
    rgb[:base_count] = rgb0[:base_count]
    support = np.zeros((n,), bool)
    if support_start < n:
        support[support_start:] = True
    return rgb, fine, mat, base_count, support


def main() -> None:
    args = _parse_args()

    src_dir = Path(args.in_route_dir)
    out = Path(args.out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    n = int(args.full_count)
    support_start = int(args.support_start) if args.support_start is not None else n

    for p in src_dir.glob("*"):
        if p.is_file():
            shutil.copy2(p, out / p.name)

    material_dir = Path(args.material_dir)
    rgb, fine, mat, base_count, support = _load_materials(material_dir, args, support_start, n)

    strict = bool(args.strict_source_lengths)
    target_rgb = load_rgb(src_dir / "gaussian_target_shifted_distribution_rgb.npy", n, strict=strict)
    source_rgb = load1(src_dir / "gaussian_source_rgb.npy", n, strict=strict)
    source_volume = load1(src_dir / "gaussian_source_volume_preserve.npy", n, strict=strict)
    human_preserve = load1(src_dir / "gaussian_human_preserve.npy", n, strict=strict)
    material_rgb = load1(src_dir / "gaussian_material_rgb.npy", n, strict=strict)
    mesh_rgb = load1(src_dir / "gaussian_mesh_rgb.npy", n, strict=strict)
    mesh_geometry = load1(src_dir / "gaussian_mesh_geometry.npy", n, strict=strict)
    add_splat = np.zeros((n,), np.float32) if args.disable_add_splat else load1(
        src_dir / "gaussian_add_splat.npy", n, strict=strict
    )
    appearance = load1(src_dir / "gaussian_appearance_edit.npy", n, strict=strict)
    target_material = load1(src_dir / "gaussian_target_material_mask.npy", n, strict=strict)
    source_anchor = load1(src_dir / "gaussian_source_anchor_edit.npy", n, strict=strict)
    uncertain = load1(src_dir / "gaussian_action_uncertain.npy", n, strict=strict)

    src_luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    src_sat = (rgb.max(1) - rgb.min(1)) / np.maximum(rgb.max(1), 1e-6)
    tgt_luma = 0.299 * target_rgb[:, 0] + 0.587 * target_rgb[:, 1] + 0.114 * target_rgb[:, 2]
    tgt_sat = (target_rgb.max(1) - target_rgb.min(1)) / np.maximum(target_rgb.max(1), 1e-6)

    scalp = fine == 18
    flame_hair = fine == 19
    material_hair_like = mat == 3
    lip_inner = fine == 7
    teeth = fine == 21
    legacy_source_hair_like = scalp & (src_luma < 0.38) & ((src_sat > 0.12) | (src_luma < 0.30))

    source_hair_map_path = Path(args.source_hair_map) if args.source_hair_map else None
    source_hair_candidate_path = Path(args.source_hair_candidate_map) if args.source_hair_candidate_map else None
    source_hair_precision_path = Path(args.source_hair_precision_map) if args.source_hair_precision_map else None

    if source_hair_candidate_path and source_hair_candidate_path.exists():
        source_hair_candidate = load1(source_hair_candidate_path, n, strict=strict) > 0.5
        source_hair_source = "candidate_precision_maps"
    else:
        source_hair_candidate = material_hair_like | scalp | flame_hair | legacy_source_hair_like
        source_hair_source = "material_or_flame_candidate"

    if source_hair_precision_path and source_hair_precision_path.exists():
        source_hair_precision = load1(source_hair_precision_path, n, strict=strict)
    elif source_hair_map_path and source_hair_map_path.exists():
        source_hair_precision = load1(source_hair_map_path, n, strict=strict)
        source_hair_source = "legacy_external_binary_as_precision"
    else:
        source_hair_precision = legacy_source_hair_like.astype(np.float32)
        source_hair_source = "legacy_fine_label_rgb_as_precision"

    source_hair_core = source_hair_candidate & (source_hair_precision >= float(args.hair_core_precision))
    source_hair_boundary = (
        source_hair_candidate
        & (source_hair_precision >= float(args.hair_boundary_precision))
        & (source_hair_precision < float(args.hair_core_precision))
    )
    source_hair_spill = source_hair_candidate & (source_hair_precision < float(args.hair_boundary_precision))
    source_hair_like = source_hair_core | source_hair_boundary

    target_hair_like = (tgt_luma < float(args.target_hair_luma_threshold)) & (
        (tgt_sat > float(args.target_hair_sat_threshold)) | (tgt_luma < 0.23)
    )

    # Preserve only source internals that should remain identity/material anchors.
    # Cloth is removed upstream from the source checkpoint and is not routed here.
    preserve_material = lip_inner | teeth
    front_ev = front_hair_evidence(Path(args.front_image) if args.front_image else None)
    target_hair_overlap = None
    target_visible = None
    if args.target_hair_overlap_map and Path(args.target_hair_overlap_map).exists():
        a = np.load(args.target_hair_overlap_map).astype(np.float32).reshape(-1)
        if strict and a.size != n:
            raise RuntimeError(f"Target hair overlap length mismatch: {a.size} != {n}")
        target_hair_overlap = np.zeros((n,), np.float32)
        target_hair_overlap[: min(n, a.size)] = a[: min(n, a.size)]
    if args.target_visible_map and Path(args.target_visible_map).exists():
        a = np.load(args.target_visible_map).astype(np.float32).reshape(-1)
        if strict and a.size != n:
            raise RuntimeError(f"Target visible length mismatch: {a.size} != {n}")
        target_visible = np.zeros((n,), np.float32)
        target_visible[: min(n, a.size)] = a[: min(n, a.size)]
    # Hair transition is deliberately target-conditioned: source hair is kept
    # only when the target still provides hair evidence, or when that source
    # hair is not front-visible and its mesh deformation is small. High-deform
    # or target-visible source hair without target hair evidence is routed to
    # hair2skin/material instead of remaining source-preserved.
    resolved_hair_routing_mode = "normal"

    # Target appearance alone can be self-referential because earlier stages may
    # keep source hair RGB in source-preserved regions. Therefore it may only
    # preserve hair when the target mesh deformation is also small. Very low
    # deformation is treated as reliable source hair even if the color evidence
    # is weak, which keeps only the true unchanged hair tips for enlarged-head
    # characters such as Megamind.
    low_deform_hair = mesh_geometry <= float(args.hair_keep_geom_max)
    strict_low_deform_hair = mesh_geometry <= float(args.hair_keep_geom_strict)
    target_hair_parser_raw = np.zeros((n,), dtype=bool)
    target_hair_parser = np.zeros((n,), dtype=bool)
    target_hair_rgb_gated = np.zeros((n,), dtype=bool)
    if target_hair_overlap is not None:
        # Preferred rule: use the target frontal parser evidence to decide
        # whether source hair remains hair. Source hair outside the frontal
        # target-visible set is kept only when it is geometrically stable; this
        # avoids preserving old hair volume on enlarged/bald target heads.
        if target_visible is None:
            target_visible_bool = np.ones((n,), dtype=bool)
        else:
            target_visible_bool = target_visible > 0.5
        # The parser is applied to target mesh renders, whose appearance is less
        # photo-like than the source/front images. Treat it as evidence only
        # where a source hair candidate actually exists; outside source hair it
        # is diagnostic noise for this routing decision.
        target_hair_parser_raw = target_hair_overlap > 0.5
        target_hair_parser = target_hair_parser_raw & source_hair_candidate
        # For the actual hair decision, trust the frontal parser overlap itself
        # within source hair candidates. RGB hair-like remains as a diagnostic,
        # because colored/stylized hair can violate a dark-hair threshold.
        target_hair_rgb_gated = target_hair_parser & target_hair_like
        target_hair = target_hair_parser
        if args.allow_high_deform_nonvisible_hair_keep:
            nonvisible_hair_keep = source_hair_core & ~target_visible_bool
        else:
            nonvisible_hair_keep = source_hair_core & ~target_visible_bool & low_deform_hair
        visible_target_hair_keep = source_hair_core & target_visible_bool & target_hair
        hair_keep = nonvisible_hair_keep | visible_target_hair_keep
        hair_convert = (source_hair_core | source_hair_boundary) & ~hair_keep
    else:
        normal_hair_keep = source_hair_core & low_deform_hair & (target_hair_like | strict_low_deform_hair)
        normal_hair_convert = (source_hair_core | source_hair_boundary) & ~normal_hair_keep
        hair_keep = normal_hair_keep
        hair_convert = normal_hair_convert
    hair_boundary_weak = source_hair_boundary & ~hair_keep & ~hair_convert
    hair_spill_weak = source_hair_spill & (source_volume > 0.2)
    hair_uncertain = hair_boundary_weak | hair_spill_weak

    # Rebuild source-preserve maps from the final target-conditioned decisions.
    # Do not inherit broad base-stage source_rgb/human_preserve maps here: those
    # maps were intentionally permissive before front-hair evidence was known,
    # and keeping them makes the final audit show stale preserve regions.
    src_rgb_new = np.zeros_like(source_rgb)
    source_volume_new = np.zeros_like(source_volume)
    human_pres_new = np.zeros_like(human_preserve)
    material_rgb_new = material_rgb.copy()
    mesh_rgb_new = mesh_rgb.copy()
    mesh_geometry_new = mesh_geometry.copy()
    add_splat_new = add_splat.copy()
    appearance_new = appearance.copy()
    target_material_new = target_material.copy()
    source_anchor_new = source_anchor.copy()
    uncertain_new = uncertain.copy()

    src_rgb_new[hair_keep] = np.maximum(src_rgb_new[hair_keep], float(args.hair_core_source_floor))
    source_volume_new[hair_keep] = np.maximum(source_volume_new[hair_keep], 0.98)
    human_pres_new[hair_keep] = np.maximum(human_pres_new[hair_keep], 0.90)
    # Final effective hair is source-preserved hair, not a target-appearance
    # region.  Suppress target RGB/material routes here to remove contradictory
    # source-vs-target supervision in true hair.
    material_rgb_new[hair_keep] = np.minimum(material_rgb_new[hair_keep], 0.02)
    mesh_rgb_new[hair_keep] = np.minimum(mesh_rgb_new[hair_keep], 0.03)
    mesh_geometry_new[hair_keep] = np.minimum(mesh_geometry_new[hair_keep], 0.04)
    add_splat_new[hair_keep] = np.minimum(add_splat_new[hair_keep], 0.03)
    appearance_new[hair_keep] = np.minimum(appearance_new[hair_keep], 0.05)
    target_material_new[hair_keep] = np.minimum(target_material_new[hair_keep], 0.02)
    source_anchor_new[hair_keep] = np.minimum(source_anchor_new[hair_keep], 0.05)

    src_rgb_new[hair_convert] = np.minimum(src_rgb_new[hair_convert], 0.03)
    human_pres_new[hair_convert] = np.minimum(human_pres_new[hair_convert], 0.05)
    source_volume_new[hair_convert] = np.maximum(source_volume_new[hair_convert], float(args.hair_converted_volume))
    material_rgb_new[hair_convert] = np.maximum(material_rgb_new[hair_convert], float(args.hair_converted_target))
    mesh_rgb_new[hair_convert] = np.maximum(mesh_rgb_new[hair_convert], 0.84)
    appearance_new[hair_convert] = np.maximum(appearance_new[hair_convert], 0.90)
    target_material_new[hair_convert] = np.maximum(target_material_new[hair_convert], 0.90)
    source_anchor_new[hair_convert] = np.maximum(source_anchor_new[hair_convert], 0.90)
    uncertain_new[hair_convert] = np.maximum(uncertain_new[hair_convert], 0.60)

    # Boundary/spill source-hair candidates should not keep source color by
    # default, but keeping some opacity coverage prevents white/transparent gaps
    # while target color settles. Boundary gets a stronger floor than spill.
    src_rgb_new[hair_uncertain & ~preserve_material] = np.minimum(src_rgb_new[hair_uncertain & ~preserve_material], 0.05)
    source_volume_new[hair_boundary_weak] = np.maximum(source_volume_new[hair_boundary_weak], float(args.hair_boundary_volume))
    source_volume_new[hair_spill_weak] = np.maximum(source_volume_new[hair_spill_weak], float(args.hair_spill_volume))
    material_rgb_new[hair_uncertain] = np.maximum(material_rgb_new[hair_uncertain], 0.72)
    target_material_new[hair_uncertain] = np.maximum(target_material_new[hair_uncertain], 0.72)
    uncertain_new[hair_boundary_weak] = np.maximum(uncertain_new[hair_boundary_weak], 0.45)
    uncertain_new[hair_spill_weak] = np.maximum(uncertain_new[hair_spill_weak], 0.62)

    # Coverage continuity is not source appearance preservation. Editable target
    # regions still need a weak source-opacity prior so splats do not solve style
    # changes by becoming transparent. Color remains controlled by target/material
    # maps because src_rgb_new is not raised here.
    target_editable = (material_rgb_new > 0.5) | (mesh_rgb_new > 0.5) | (appearance_new > 0.5) | (target_material_new > 0.5)
    coverage_region = target_editable & ~preserve_material
    high_deform_coverage = coverage_region & (mesh_geometry > 0.5)
    source_volume_new[coverage_region] = np.maximum(source_volume_new[coverage_region], float(args.editable_coverage_floor))
    source_volume_new[high_deform_coverage] = np.maximum(
        source_volume_new[high_deform_coverage], float(args.high_deform_coverage_floor)
    )

    # Preserve non-hair source materials after target-conditioned hair routing.
    src_rgb_new[preserve_material] = np.maximum(src_rgb_new[preserve_material], source_rgb[preserve_material])
    source_volume_new[preserve_material] = np.maximum(source_volume_new[preserve_material], source_volume[preserve_material])
    human_pres_new[preserve_material] = np.maximum(human_pres_new[preserve_material], human_preserve[preserve_material])
    material_rgb_new[preserve_material] = np.minimum(material_rgb_new[preserve_material], 0.02)
    mesh_rgb_new[preserve_material] = np.minimum(mesh_rgb_new[preserve_material], 0.02)
    mesh_geometry_new[preserve_material] = np.minimum(mesh_geometry_new[preserve_material], 0.02)
    add_splat_new[preserve_material] = np.minimum(add_splat_new[preserve_material], 0.02)
    appearance_new[preserve_material] = np.minimum(appearance_new[preserve_material], 0.02)
    target_material_new[preserve_material] = np.minimum(target_material_new[preserve_material], 0.02)
    source_anchor_new[preserve_material] = np.minimum(source_anchor_new[preserve_material], 0.02)

    # Separate source preservation from opacity/coverage continuity.
    # source_volume_new is intentionally broad because it is an opacity/coverage
    # floor used by source_alpha_preserve.  The canonical src_pres map below
    # is the single hard source-preserve decision used for source color,
    # structure, cleanup protection, and hard volume preservation.
    source_volume_hard_keep = np.zeros_like(source_volume_new)
    source_volume_hard_keep[hair_keep] = np.maximum(source_volume_hard_keep[hair_keep], 0.98)
    source_volume_hard_keep[preserve_material] = np.maximum(source_volume_hard_keep[preserve_material], source_volume_new[preserve_material])
    src_pres = np.clip(
        np.maximum.reduce([src_rgb_new, source_volume_hard_keep, human_pres_new]),
        0.0,
        1.0,
    )

    # Canonical target-side routes. The method exposes only two target
    # responsibilities: geometry following and appearance application. The
    # legacy mesh/material RGB masks below are compatibility aliases derived
    # from tgt_app so downstream optimizers do not see a third target route.
    tgt_geo = np.clip(mesh_geometry_new, 0.0, 1.0)
    tgt_app = np.clip(np.maximum.reduce([material_rgb_new, target_material_new, appearance_new]), 0.0, 1.0)
    tgt_app[hair_keep | preserve_material] = 0.0

    updates = {
        # Canonical current names used for method/QA visualization.
        "src_pres": src_pres,
        "tgt_geo": tgt_geo,
        "tgt_app": tgt_app,
        "uncertain_region": uncertain_new,

        # Historical optimizer-facing aliases. Keep these names stable, but
        # make their target-side responsibility come from tgt_geo/tgt_app.
        "target_geometry_follow": tgt_geo,
        "target_appearance_apply": tgt_app,
        "target_texture_weight": tgt_app,
        "mesh_geometry": tgt_geo,
        "mesh_rgb": tgt_app,
        "material_rgb": tgt_app,
        "appearance_edit": tgt_app,
        "target_material_mask": tgt_app,

        "source_alpha_preserve": source_volume_new,
        "source_volume_preserve": source_volume_new,
        "surf_cover": source_volume_new,
        "material_tone_weight": tgt_app,
        "target_shifted_distribution_weight": tgt_app,
        "source_anchor_edit": source_anchor_new,
        "action_source_alpha": source_volume_new,
        "action_target_mean_rgb": tgt_app,
        "action_target_distribution": tgt_app,
        "action_source_luma_residual": np.clip(tgt_app * (1.0 - src_pres), 0.0, 1.0),
        "action_source_chroma_residual": np.clip(tgt_app * (1.0 - src_pres), 0.0, 1.0),
        "action_opacity_distribution": source_volume_new,
        "action_scale_distribution": np.clip(np.maximum(source_volume_new, tgt_geo), 0.0, 1.0),
        "action_target_texture_trust": tgt_app,
        "action_mesh_geometry": tgt_geo,
        "action_uncertain": uncertain_new,
        "hair": hair_keep.astype(np.float32),
        "hair2skin": hair_convert.astype(np.float32),
        "hair_boundary_weak": hair_boundary_weak.astype(np.float32),
        "hair_spill_weak": hair_spill_weak.astype(np.float32),
    }
    if not args.disable_add_splat:
        updates["add_splat"] = add_splat_new
        updates["action_support"] = add_splat_new
    diagnostics = {
        "diag_source_hair_candidate": source_hair_candidate.astype(np.float32),
        "diag_source_hair_precision": source_hair_precision.astype(np.float32),
        "diag_source_hair_core": source_hair_core.astype(np.float32),
        "diag_source_hair_boundary": source_hair_boundary.astype(np.float32),
        "diag_source_hair_spill": source_hair_spill.astype(np.float32),
        "diag_source_hair_like": source_hair_like.astype(np.float32),
        "diag_legacy_source_hair_like": legacy_source_hair_like.astype(np.float32),
        "diag_target_hair_like": target_hair_like.astype(np.float32),
        "diag_target_hair_parser_raw": target_hair_parser_raw.astype(np.float32),
        "diag_target_hair_parser": target_hair_parser.astype(np.float32),
        "diag_target_hair_parser_rgb_gated": target_hair_rgb_gated.astype(np.float32),
        "diag_target_visible": (target_visible if target_visible is not None else np.zeros((n,), np.float32)),
        "diag_target_hair_overlap": (target_hair_overlap if target_hair_overlap is not None else np.zeros((n,), np.float32)),
    }
    if args.save_diagnostics:
        updates.update(diagnostics)
    for name, arr in updates.items():
        np.save(out / f"gaussian_{name}.npy", np.clip(arr, 0.0, 1.0).astype(np.float32))

    comp = np.stack([src_pres, tgt_app, source_volume_new], axis=1)
    sheet_maps = {
        "tgt_geo": tgt_geo,
        "tgt_app": tgt_app,
        "src_pres": src_pres,
        "surf_cover": source_volume_new,
        "hair": hair_keep.astype(np.float32),
        "hair2skin": hair_convert.astype(np.float32),
        "uncertain_region": uncertain_new,
    }
    if not args.disable_add_splat:
        sheet_maps["add_splat"] = add_splat_new
    save_sheet(
        out / "core_route_summary.png",
        sheet_maps,
        {
            "R src_pres / G tgt_app / B surf_cover": comp,
            "target_shifted_rgb": target_rgb,
        },
    )

    summary = {
        "version": "ems4d_core_routing_front_hair_v1",
        "character": args.character,
        "in_route_dir": str(src_dir),
        "out_dir": str(out),
        "material_dir": str(material_dir),
        "base_count": int(base_count),
        "counts": {
            "source_hair_candidate": int(source_hair_candidate.sum()),
            "source_hair_core": int(source_hair_core.sum()),
            "source_hair_boundary": int(source_hair_boundary.sum()),
            "source_hair_spill": int(source_hair_spill.sum()),
            "source_hair_like": int(source_hair_like.sum()),
            "target_hair_like": int(target_hair_like.sum()),
            "target_hair_parser_raw": int(target_hair_parser_raw.sum()),
            "target_hair_parser": int(target_hair_parser.sum()),
            "target_hair_parser_rgb_gated": int(target_hair_rgb_gated.sum()),
            "low_deform_hair": int((source_hair_like & low_deform_hair).sum()),
            "strict_low_deform_hair": int((source_hair_like & strict_low_deform_hair).sum()),
            "hair_keep": int(hair_keep.sum()),
            "hair_convert": int(hair_convert.sum()),
            "hair_boundary_weak": int(hair_boundary_weak.sum()),
            "hair_spill_weak": int(hair_spill_weak.sum()),
            "hair_uncertain": int(hair_uncertain.sum()),
            "coverage_region": int(coverage_region.sum()),
            "high_deform_coverage": int(high_deform_coverage.sum()),
            "support": int(support.sum()),
        },
        "diagnostic_counts": {
            "target_hair_parser_raw": int(target_hair_parser_raw.sum()),
            "target_hair_parser": int(target_hair_parser.sum()),
            "target_hair_parser_rgb_gated": int(target_hair_rgb_gated.sum()),
            "target_visible": int((target_visible > 0.5).sum()) if target_visible is not None else 0,
            "target_hair_overlap": int((target_hair_overlap > 0.5).sum()) if target_hair_overlap is not None else 0,
        },
        "core_maps": {
            k: stat(updates[k])
            for k in ("tgt_geo", "tgt_app", "src_pres", "surf_cover")
        },
        "auxiliary_maps": {
            k: stat(updates[k])
            for k in ("hair", "hair2skin", "uncertain_region")
        },
        "optimizer_aliases": [
            "target_geometry_follow",
            "target_appearance_apply",
            "target_texture_weight",
            "mesh_geometry",
            "mesh_rgb",
            "material_rgb",
            "appearance_edit",
            "target_material_mask",
            "source_alpha_preserve",
            "source_volume_preserve",
            "material_tone_weight",
            "target_shifted_distribution_weight",
            "source_anchor_edit",
        ],
        "hyperparameters": {
            "target_hair_luma_threshold": float(args.target_hair_luma_threshold),
            "target_hair_sat_threshold": float(args.target_hair_sat_threshold),
            "hair_keep_geom_max": float(args.hair_keep_geom_max),
            "hair_keep_geom_strict": float(args.hair_keep_geom_strict),
            "hair_converted_volume": float(args.hair_converted_volume),
            "hair_core_precision": float(args.hair_core_precision),
            "hair_boundary_precision": float(args.hair_boundary_precision),
            "hair_boundary_volume": float(args.hair_boundary_volume),
            "hair_spill_volume": float(args.hair_spill_volume),
            "editable_coverage_floor": float(args.editable_coverage_floor),
            "high_deform_coverage_floor": float(args.high_deform_coverage_floor),
            "hair_uncertain_coverage": float(args.hair_uncertain_coverage),
            "mesh_rgb_floor": float(args.mesh_rgb_floor),
            "hair_routing_mode_requested": args.hair_routing_mode,
            "hair_routing_mode_resolved": resolved_hair_routing_mode,
            "source_hair_source": source_hair_source,
            "source_hair_map": str(source_hair_map_path) if source_hair_map_path else "",
            "source_hair_candidate_map": str(source_hair_candidate_path) if source_hair_candidate_path else "",
            "source_hair_precision_map": str(source_hair_precision_path) if source_hair_precision_path else "",
            "legacy_source_hair_like_count": int(legacy_source_hair_like.sum()),
            "front_hair_evidence": front_ev,
            "target_hair_overlap_map": args.target_hair_overlap_map,
            "target_visible_map": args.target_visible_map,
            "target_hair_overlap_used": bool(target_hair_overlap is not None),
            "strict_source_lengths": bool(args.strict_source_lengths),
            "add_splat_enabled": not args.disable_add_splat,
            "target_hair_overlap_count": int((target_hair_overlap > 0.5).sum()) if target_hair_overlap is not None else 0,
            "target_visible_count": int((target_visible > 0.5).sum()) if target_visible is not None else 0,
        },
        "policy": (
            "Target-conditioned hair transition routing: source hair is preserved only when the target front still has hair evidence, "
            "or when the source hair is not target-front-visible and its target mesh deformation is small. "
            "High-deformation or target-visible source hair without target hair evidence becomes hair2skin/material. "
            "Boundary/spill candidates keep only weak coverage and target appearance, which avoids preserving source hair color on ears/skin."
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


class MapRouteRefinementBackendError(RuntimeError):
    """Raised when the route-refinement backend cannot bind exactly."""


REFERENCE_SCRIPT = EMMS_DEPENDENCY_SOURCE_ROOT / (
    "emms-scientific-runtime-v1-adbd99b82822467dc326/ems4d/analysis/"
    "refine_action_routes.py"
)
FUNCTION_NAMES = (
    "load1",
    "load_rgb",
    "save_sheet",
    "stat",
    "front_hair_evidence",
    "_parse_args",
    "_load_materials",
    "main",
)


def run(argv: Sequence[str] | None = None) -> int:
    from emma.algorithms.editability.adapters.stage import (
        install_exact_stage,
        load_reference_stage,
        run_stage,
    )

    native_stage = sys.modules[__name__]
    detached, reference_path, stage_argv = load_reference_stage(
        argv, REFERENCE_SCRIPT, "_emms_detached_route_refinement", MapRouteRefinementBackendError,
    )
    dependency_names = (
        "argparse", "json", "shutil", "Path", "np", "Image", "ImageDraw",
    )
    functions = install_exact_stage(
        native=native_stage,
        detached=detached,
        function_names=FUNCTION_NAMES,
        dependency_names=dependency_names,
        error_type=MapRouteRefinementBackendError,
    )
    return run_stage(functions["main"], reference_path, stage_argv)

if __name__ == "__main__":
    raise SystemExit(run())
