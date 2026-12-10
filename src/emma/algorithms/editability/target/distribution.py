"""Qualified target-distribution stage functions."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw

from emma.paths import EMMS_DEPENDENCY_SOURCE_ROOT


def sh2rgb(dc: np.ndarray) -> np.ndarray:
    if dc.ndim == 3:
        dc = dc[:, 0, :]
    return np.clip(dc * SH_C0 + 0.5, 0.0, 1.0).astype(np.float32)


def load_features_dc(checkpoint: Path) -> np.ndarray:
    ckpt = torch.load(str(checkpoint), map_location="cpu")
    obj = ckpt[0] if isinstance(ckpt, (tuple, list)) else ckpt
    if isinstance(obj, dict):
        for key in ("_features_dc", "features_dc"):
            if key in obj:
                return obj[key].detach().cpu().numpy().astype(np.float32)
    if isinstance(obj, (tuple, list)):
        for x in obj:
            if torch.is_tensor(x) and x.ndim == 3 and x.shape[1] == 1 and x.shape[2] == 3:
                return x.detach().cpu().numpy().astype(np.float32)
    raise RuntimeError(f"Could not find features_dc in {checkpoint}")


def load_map(route: Path, name: str, n: int, default: float = 0.0) -> np.ndarray:
    p = route / f"gaussian_{name}.npy"
    out = np.full((n,), float(default), np.float32)
    if p.exists():
        a = np.load(p).astype(np.float32).reshape(-1)
        out[: min(n, a.size)] = a[: min(n, a.size)]
    return np.clip(out, 0.0, 1.0)


def load_rgb_map(route: Path, name: str, n: int, default: np.ndarray) -> np.ndarray:
    p = route / f"gaussian_{name}.npy"
    out = np.repeat(default.reshape(1, 3).astype(np.float32), n, axis=0)
    if p.exists():
        a = np.load(p).astype(np.float32).reshape(-1, 3)
        out[: min(n, a.shape[0])] = a[: min(n, a.shape[0])]
    return np.clip(out, 0.0, 1.0)


def read_rgb(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    return np.asarray(im, np.float32) / 255.0


def read_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    if not path or not path.exists():
        return np.ones(shape, bool)
    im = Image.open(path).convert("L")
    if im.size != (shape[1], shape[0]):
        im = im.resize((shape[1], shape[0]), Image.BILINEAR)
    return np.asarray(im, np.float32) > 32.0


def fg_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    yy, xx = np.where(mask)
    if yy.size == 0:
        return 0, 0, mask.shape[1] - 1, mask.shape[0] - 1
    return int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())


def editable_pixel_mask(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    x0, y0, x1, y1 = fg_bbox(mask)
    yy, xx = np.mgrid[:h, :w]
    bw = max(1, x1 - x0 + 1)
    bh = max(1, y1 - y0 + 1)
    nx = (xx - x0) / bw
    ny = (yy - y0) / bh
    mx = np.maximum.reduce(rgb, axis=2)
    mn = np.minimum.reduce(rgb, axis=2)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    sat = (mx - mn) / np.maximum(mx, 1e-6)

    # Generic foreground material region: remove white bg, very dark hair/eyes,
    # and bottom clothing band. Keep ears/neck/face without naming a character.
    not_bg = lum < 0.94
    not_dark_hair = ~((lum < 0.22) & (sat < 0.55))
    not_bottom_cloth = ny < 0.86
    not_top_hair_core = ~((ny < 0.18) & (lum < 0.36))
    central_or_side_head = (ny > 0.10) & (ny < 0.88) & (nx > -0.10) & (nx < 1.10)
    return mask & not_bg & not_dark_hair & not_bottom_cloth & not_top_hair_core & central_or_side_head


def robust_stats(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    pix = rgb[mask]
    if pix.shape[0] < 64:
        pix = rgb.reshape(-1, 3)
    lum = 0.299 * pix[:, 0] + 0.587 * pix[:, 1] + 0.114 * pix[:, 2]
    lo, hi = np.quantile(lum, [0.08, 0.92])
    keep = (lum >= lo) & (lum <= hi)
    pix = pix[keep]
    if pix.shape[0] < 64:
        pix = rgb[mask]
    med = np.median(pix, axis=0).astype(np.float32)
    std = pix.std(axis=0).astype(np.float32)
    return np.clip(med, 0, 1), std, int(pix.shape[0])


def collect_mesh_tone(mesh_render_dir: Path) -> tuple[np.ndarray, np.ndarray, int]:
    all_pix = []
    for p in sorted(mesh_render_dir.glob("00000_*.png")):
        alpha = mesh_render_dir / "_mesh_alpha" / p.name
        if not alpha.exists():
            continue
        rgb = read_rgb(p)
        mask = read_mask(alpha, rgb.shape[:2])
        em = editable_pixel_mask(rgb, mask)
        pix = rgb[em]
        if pix.shape[0] > 64:
            all_pix.append(pix)
    if not all_pix:
        return np.array([0.45, 0.50, 0.33], np.float32), np.zeros(3, np.float32), 0
    pix = np.concatenate(all_pix, axis=0)
    lum = 0.299 * pix[:, 0] + 0.587 * pix[:, 1] + 0.114 * pix[:, 2]
    lo, hi = np.quantile(lum, [0.06, 0.94])
    pix = pix[(lum >= lo) & (lum <= hi)]
    return np.median(pix, axis=0).astype(np.float32), pix.std(axis=0).astype(np.float32), int(pix.shape[0])


def weighted_stats(x: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    w = np.clip(w.astype(np.float32), 0.0, 1.0)
    s = float(w.sum())
    if s < 1e-6:
        return float(x.mean()), float(x.std() + 1e-6)
    mean = float((x * w).sum() / s)
    var = float(((x - mean) ** 2 * w).sum() / s)
    return mean, max(var ** 0.5, 1e-6)


def save_tone_panel(out: Path, front_rgb: np.ndarray, front_mask: np.ndarray, mesh_tone: np.ndarray, front_tone: np.ndarray, final_tone: np.ndarray) -> None:
    h, w = front_mask.shape
    overlay = front_rgb.copy()
    overlay[front_mask] = overlay[front_mask] * 0.45 + np.array([1.0, 0.2, 0.1], np.float32) * 0.55
    sw = 180
    panel = Image.new("RGB", (w * 2 + sw, h), (255, 255, 255))
    panel.paste(Image.fromarray((front_rgb * 255).astype(np.uint8)), (0, 0))
    panel.paste(Image.fromarray((overlay * 255).astype(np.uint8)), (w, 0))
    draw = ImageDraw.Draw(panel)
    y = 16
    for name, col in [("front", front_tone), ("mesh", mesh_tone), ("final", final_tone)]:
        c = tuple((np.clip(col, 0, 1) * 255).astype(np.uint8).tolist())
        draw.text((w * 2 + 8, y), name, fill=(0, 0, 0))
        draw.rectangle((w * 2 + 8, y + 20, w * 2 + sw - 12, y + 58), fill=c, outline=(0, 0, 0))
        y += 76
    panel.save(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", required=True)
    ap.add_argument("--route-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--front-image", required=True)
    ap.add_argument("--front-alpha", default="")
    ap.add_argument("--mesh-render-dir", required=True)
    ap.add_argument("--human-checkpoint", default=str(DEFAULT_HUMAN_CKPT))
    ap.add_argument("--front-weight", type=float, default=0.70)
    ap.add_argument("--residual-luma-scale", type=float, default=0.20)
    ap.add_argument("--residual-chroma-scale", type=float, default=0.045)
    args = ap.parse_args()

    src = Path(args.route_dir)
    out = Path(args.out_dir)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)

    n = int(np.load(out / "gaussian_material_tone_weight.npy").reshape(-1).shape[0])
    target_w = load_map(out, "action_target_mean_rgb", n, 0.0)
    source_luma_w = load_map(out, "action_source_luma_residual", n, 0.0)
    source_chroma_w = load_map(out, "action_source_chroma_residual", n, 0.0)
    source_rgb = load_map(out, "source_rgb", n, 0.0)
    src_pres = load_map(out, "src_pres", n, 0.0)

    front_rgb = read_rgb(Path(args.front_image))
    front_alpha_path = Path(args.front_alpha) if args.front_alpha else Path("")
    front_alpha = read_mask(front_alpha_path, front_rgb.shape[:2])
    front_em = editable_pixel_mask(front_rgb, front_alpha)
    front_tone, front_std, front_n = robust_stats(front_rgb, front_em)
    mesh_tone, mesh_std, mesh_n = collect_mesh_tone(Path(args.mesh_render_dir))
    fw = float(np.clip(args.front_weight, 0.0, 1.0))
    final_tone = np.clip(fw * front_tone + (1.0 - fw) * mesh_tone, 0.0, 1.0).astype(np.float32)

    human_rgb = sh2rgb(load_features_dc(Path(args.human_checkpoint)))
    n_human = min(human_rgb.shape[0], n)

    material_tone_rgb = np.repeat(final_tone.reshape(1, 3), n, axis=0).astype(np.float32)
    base_rgb = load_rgb_map(out, "material_tone_rgb", n, final_tone)
    preserve = np.clip(np.maximum(source_rgb, src_pres), 0.0, 1.0)
    blend = np.clip(target_w * (1.0 - 0.70 * preserve), 0.0, 1.0)[:, None]
    material_tone_rgb = np.clip(base_rgb * (1.0 - blend) + final_tone[None, :] * blend, 0.0, 1.0)

    # The RGB prior image should be meaningful even where the material-tone
    # weight is zero. Keep explicit source-preserve areas in source color so
    # diagnostics do not show stale target/olive color on hair, cloth, teeth, etc.
    source_preserve = (preserve[:n_human] > 0.50) | (target_w[:n_human] < 1e-4)
    material_tone_rgb[:n_human][source_preserve] = human_rgb[:n_human][source_preserve]
    active_w = target_w[:n_human] * (source_rgb[:n_human] < 0.50).astype(np.float32)
    h = human_rgb[:n_human]
    h_luma = (0.299 * h[:, 0] + 0.587 * h[:, 1] + 0.114 * h[:, 2]).astype(np.float32)
    lm, ls = weighted_stats(h_luma, active_w)
    lres = np.clip((h_luma - lm) / ls, -2.0, 2.0)[:, None]
    h_chroma = h - h_luma[:, None]
    if float(active_w.sum()) > 1e-6:
        cm = (h_chroma * active_w[:, None]).sum(axis=0) / max(float(active_w.sum()), 1e-6)
        cv = ((h_chroma - cm[None, :]) ** 2 * active_w[:, None]).sum(axis=0) / max(float(active_w.sum()), 1e-6)
        cs = np.sqrt(np.maximum(cv, 1e-6))
    else:
        cm = h_chroma.mean(axis=0)
        cs = np.maximum(h_chroma.std(axis=0), 1e-6)
    cres = np.clip((h_chroma - cm[None, :]) / cs[None, :], -1.5, 1.5)

    target_rgb = material_tone_rgb.copy()
    shifted = (
        material_tone_rgb[:n_human]
        + float(args.residual_luma_scale) * source_luma_w[:n_human, None] * lres
        + float(args.residual_chroma_scale) * source_chroma_w[:n_human, None] * cres
    )
    target_rgb[:n_human] = np.clip(shifted, 0.0, 1.0)
    target_rgb[:n_human][source_preserve] = human_rgb[:n_human][source_preserve]

    np.save(out / "gaussian_material_tone_rgb.npy", material_tone_rgb.astype(np.float32))
    np.save(out / "gaussian_target_shifted_distribution_rgb.npy", target_rgb.astype(np.float32))
    np.save(out / "gaussian_target_shifted_distribution_weight.npy", target_w.astype(np.float32))
    # Optimizer compatibility: material_tone_weight is now a real target-conditioned map.
    np.save(out / "gaussian_material_tone_weight.npy", target_w.astype(np.float32))

    save_tone_panel(out / "character_conditioned_tone_probe.png", front_rgb, front_em, mesh_tone, front_tone, final_tone)
    meta = {
        "version": "generic_v32_character_conditioned_target_distribution_v1",
        "character": args.character,
        "source_route_dir": str(src),
        "out_dir": str(out),
        "front_image": args.front_image,
        "front_alpha": args.front_alpha,
        "mesh_render_dir": args.mesh_render_dir,
        "front_weight": fw,
        "front_tone": front_tone.round(6).tolist(),
        "front_std": front_std.round(6).tolist(),
        "front_num_pixels": front_n,
        "mesh_tone": mesh_tone.round(6).tolist(),
        "mesh_std": mesh_std.round(6).tolist(),
        "mesh_num_pixels": mesh_n,
        "final_tone": final_tone.round(6).tolist(),
        "target_rgb_mean": target_rgb.mean(axis=0).round(6).tolist(),
        "target_rgb_std": target_rgb.std(axis=0).round(6).tolist(),
        "material_tone_rgb_mean": material_tone_rgb.mean(axis=0).round(6).tolist(),
        "material_tone_rgb_std": material_tone_rgb.std(axis=0).round(6).tolist(),
    }
    (out / "character_conditioned_tone_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


class MapTargetDistributionBackendError(RuntimeError):
    """Raised when the target-distribution backend cannot bind exactly."""


REFERENCE_SCRIPT = EMMS_DEPENDENCY_SOURCE_ROOT / (
    "emms-scientific-runtime-v1-adbd99b82822467dc326/ems4d/analysis/"
    "build_target_distribution.py"
)
FUNCTION_NAMES = (
    "sh2rgb",
    "load_features_dc",
    "load_map",
    "load_rgb_map",
    "read_rgb",
    "read_mask",
    "fg_bbox",
    "editable_pixel_mask",
    "robust_stats",
    "collect_mesh_tone",
    "weighted_stats",
    "save_tone_panel",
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
        argv, REFERENCE_SCRIPT, "_emms_detached_target_distribution", MapTargetDistributionBackendError,
    )
    dependency_names = (
        "argparse", "json", "shutil", "Path", "np", "torch", "Image", "ImageDraw", "SH_C0",
        "DEFAULT_HUMAN_CKPT",
    )
    functions = install_exact_stage(
        native=native_stage,
        detached=detached,
        function_names=FUNCTION_NAMES,
        dependency_names=dependency_names,
        error_type=MapTargetDistributionBackendError,
    )
    return run_stage(functions["main"], reference_path, stage_argv)

if __name__ == "__main__":
    raise SystemExit(run())
