"""Qualified route-render stage functions."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont

from emma.paths import EMMS_DEPENDENCY_SOURCE_ROOT

MAP_SPECS = {}
OUTPUT_ROOT = Path(".")
render = None
apply_external_flame_motion_fields = None
build_ga_scene_multiview_items = None
load_checkpoint = None
replace_flame_shape_static_from_npz = None
replace_flame_template_with_obj = None
build_dummy_args_for_extract = None
Scene = None
FlameGaussianModel = None
RGB2SH = None


def parse_list(s):
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


@torch.no_grad()
def apply_single_motion_npz(gaussians, npz_path: str, fields: str) -> dict[str, float]:
    if not npz_path:
        return {}
    data = np.load(npz_path)
    selected = [field.strip() for field in str(fields).split(",") if field.strip()]
    valid = {"translation", "rotation", "neck_pose", "jaw_pose", "eyes_pose", "expr"}
    unknown = sorted(set(selected) - valid)
    if unknown:
        raise ValueError(f"Unknown motion fields: {unknown}; valid={sorted(valid)}")
    copied = {}
    for key in selected:
        if key not in data or key not in gaussians.flame_param:
            continue
        target = gaussians.flame_param[key]
        value = torch.from_numpy(data[key]).to(device=target.device, dtype=target.dtype)
        if value.dim() == target.dim() and value.shape[0] == 1:
            value = value[0]
        if value.shape != target.shape[1:]:
            raise RuntimeError(f"{key} shape mismatch: npz {tuple(value.shape)} vs target timestep {tuple(target.shape[1:])}")
        gaussians.flame_param[key] = value.unsqueeze(0).expand(target.shape[0], *value.shape).clone()
        copied[key] = float(torch.linalg.vector_norm(value).detach().cpu())
    if "dynamic_offset" in gaussians.flame_param:
        gaussians.flame_param["dynamic_offset"] = torch.zeros_like(gaussians.flame_param["dynamic_offset"])
        copied["dynamic_offset"] = 0.0
    if gaussians.flame_param_orig is not None:
        gaussians.flame_param_orig = {k: v.detach().clone() for k, v in gaussians.flame_param.items()}
    gaussians.select_mesh_by_timestep(0)
    return copied


def route_item_is_front(idx: int, name: str, extra_front: bool, front_ids: set[int]) -> bool:
    if extra_front:
        return idx == 0 and str(name).startswith("extra_front")
    if "ga_cam_" not in str(name):
        return False
    try:
        cam_id = int(str(name).split("ga_cam_", 1)[1].split("_", 1)[0])
    except Exception:
        return False
    return cam_id in front_ids


def scalar_colors(values, color):
    v = np.clip(values.astype(np.float32), 0.0, 1.0)[:, None]
    base = np.full((v.shape[0], 3), 0.94, dtype=np.float32)
    color = np.asarray(color, dtype=np.float32)[None, :]
    return np.clip(base * (1.0 - v) + color * v, 0.0, 1.0)


def blend_route_color(out, values, color, strength):
    if values is None:
        return out
    alpha = np.clip(values.astype(np.float32) * float(strength), 0.0, 1.0)[:, None]
    color = np.asarray(color, dtype=np.float32)[None, :]
    return out * (1.0 - alpha) + color * alpha


def composite_colors(maps):
    n = next(iter(maps.values())).shape[0]
    out = np.full((n, 3), 0.94, dtype=np.float32)

    # Broad/weak responsibilities go first; more decisive routing decisions are
    # layered later so target conversion and source preservation are visible.
    out = blend_route_color(out, maps.get("surf_cover"), (0.72, 0.82, 1.00), 0.32)
    out = blend_route_color(out, maps.get("tgt_app"), (0.72, 0.18, 0.95), 0.72)
    out = blend_route_color(out, maps.get("tgt_geo"), (0.04, 0.78, 0.08), 0.55)
    out = blend_route_color(out, maps.get("add_splat"), (0.95, 0.05, 0.88), 0.60)

    out = blend_route_color(out, maps.get("hair"), (0.10, 0.08, 0.06), 0.70)
    out = blend_route_color(out, maps.get("hair2skin"), (0.65, 0.95, 0.25), 0.92)
    out = blend_route_color(out, maps.get("src_pres"), (0.08, 0.20, 0.95), 0.85)
    out = blend_route_color(out, maps.get("uncertain_region"), (0.95, 0.08, 0.05), 0.55)
    return np.clip(out, 0.0, 1.0)


def load_maps(route_dir, n):
    route_dir = Path(route_dir)
    maps = {}
    for name in MAP_SPECS:
        if name == "composite":
            continue
        p = route_dir / f"gaussian_{name}.npy"
        if not p.exists():
            continue
        v = np.load(p).astype(np.float32).reshape(-1)
        if v.shape[0] < n:
            pad = np.zeros((n - v.shape[0],), dtype=np.float32)
            v = np.concatenate([v, pad], axis=0)
        elif v.shape[0] > n:
            v = v[:n]
        maps[name] = v
    if not maps:
        raise RuntimeError(f"No gaussian route maps found in {route_dir}")
    return maps


def qstats(x):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    q = np.quantile(x, [0.5, 0.9, 0.99])
    return {"mean": float(x.mean()), "median": float(q[0]), "p90": float(q[1]), "p99": float(q[2]), "max": float(x.max())}


def load_gaussian_model(args):
    dataset, opt = build_dummy_args_for_extract(args.source_path, str(Path(args.out_dir) / "_dummy_scene"))
    dataset.bind_to_mesh = True
    Path(dataset.model_path).mkdir(parents=True, exist_ok=True)
    gaussians = FlameGaussianModel(dataset.sh_degree, dataset.disable_flame_static_offset, dataset.not_finetune_flame_params, n_shape=300)
    scene = Scene(dataset, gaussians, load_iteration=None, shuffle=False)
    load_checkpoint(gaussians, opt, args.checkpoint, different_data=True)
    if getattr(args, "vhap_param", ""):
        replace_flame_shape_static_from_npz(gaussians, args.vhap_param)
        gaussians.select_mesh_by_timestep(0)
    elif args.vhap_template_mesh:
        replace_flame_template_with_obj(
            gaussians,
            args.vhap_template_mesh,
            zero_shape_and_static_offset=True,
            zero_motion=True,
        )
    if getattr(args, "flame_motion_source_dir", ""):
        apply_external_flame_motion_fields(
            gaussians,
            args.flame_motion_source_dir,
            args.flame_motion_fields,
        )
    return gaussians, scene


@torch.no_grad()
def verify_source_timestep_motion(
    gaussians,
    source_path: str,
    timestep: int,
    atol: float = 1.0e-6,
    identity_policy: str = "target shape/static identity",
) -> dict:
    """Verify runtime motion against the source dataset while keeping target identity."""
    motion_path = Path(source_path) / "flame_param" / f"{int(timestep):05d}.npz"
    if not motion_path.is_file():
        raise FileNotFoundError(f"Source FLAME motion not found: {motion_path}")
    source = np.load(motion_path)
    fields = {}
    max_error = 0.0
    for key in (
        "translation",
        "rotation",
        "neck_pose",
        "jaw_pose",
        "eyes_pose",
        "expr",
    ):
        if key not in source or key not in gaussians.flame_param:
            raise RuntimeError(f"Missing source timestep motion field: {key}")
        expected = torch.from_numpy(source[key]).to(
            device=gaussians.flame_param[key].device,
            dtype=gaussians.flame_param[key].dtype,
        )
        if expected.ndim > 1 and expected.shape[0] == 1:
            expected = expected[0]
        actual = gaussians.flame_param[key][int(timestep)]
        if actual.shape != expected.shape:
            raise RuntimeError(
                f"Source timestep field shape mismatch for {key}: "
                f"{tuple(actual.shape)} vs {tuple(expected.shape)}"
            )
        error = float((actual - expected).abs().max().item())
        max_error = max(max_error, error)
        fields[key] = {
            "l2": float(actual.norm().item()),
            "max_abs": float(actual.abs().max().item()),
            "source_max_abs_error": error,
        }
    if max_error > atol:
        raise RuntimeError(
            f"Runtime FLAME timestep {timestep} does not match source motion: "
            f"max_abs_error={max_error:.3e} > {atol:.3e}"
        )
    return {
        "policy": f"source dataset timestep motion with {identity_policy}",
        "timestep": int(timestep),
        "source_npz": str(motion_path),
        "max_abs_error": max_error,
        "tolerance": float(atol),
        "fields": fields,
    }


def apply_route_color(gaussians, rgb):
    rgb_t = torch.from_numpy(rgb).float().cuda()
    sh = RGB2SH(rgb_t).view(-1, 1, 3).contiguous()
    gaussians._features_dc = nn.Parameter(sh.requires_grad_(False))
    gaussians._features_rest = nn.Parameter(torch.zeros_like(gaussians._features_rest, device="cuda").requires_grad_(False))
    gaussians.active_sh_degree = 0


def tensor_to_pil(img):
    arr = img.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((arr * 255.0).astype(np.uint8))


def add_label(im, text):
    im = im.copy()
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    box = draw.textbbox((0, 0), text, font=font)
    draw.rectangle((0, 0, min(im.width, box[2] + 10), box[3] + 8), fill=(255, 255, 255))
    draw.text((5, 4), text, fill=(0, 0, 0), font=font)
    return im


def save_grid(images, rows, cols, path):
    w, h = images[0].size
    canvas = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))
    for i, im in enumerate(images):
        canvas.paste(im, ((i % cols) * w, (i // cols) * h))
    canvas.save(path)


def clean_route_render_dir(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for pattern in ("real_ga_scene_route_*.png", "summary.json"):
        for path in out_dir.glob(pattern):
            path.unlink()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--route_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--source_path", default="data/cluster/ikarus/sqian/project/dynamic-head-avatars/code/multi-view-head-tracker/export/306_EMO-1_v16_DS2-0.5x_lmkSTAR_teethV3_SMOOTH_offsetS_whiteBg_maskBelowLine")
    ap.add_argument("--vhap_template_mesh", default="")
    ap.add_argument("--vhap-param", dest="vhap_param", default="", help="Render maps on GA bound mesh after copying only VHAP shape/static_offset.")
    ap.add_argument("--flame_motion_source_dir", default="")
    ap.add_argument("--flame_motion_fields", default="")
    ap.add_argument("--ga_mv_camera_ids", default="0,6,8,10,15")
    ap.add_argument("--ga_mv_timestep", type=int, default=0)
    ap.add_argument("--ga_mv_front_camera_ids", default="8")
    ap.add_argument("--ga_mv_front_gt_path", default=str(OUTPUT_ROOT / "front_style_ga8_shift_from_raw_v1/front_style_ga8_shifted_raw_front.png"))
    ap.add_argument("--ga_mv_extra_front_camera_json", default="")
    ap.add_argument("--motion-npz", default="", help="Optional FLAME npz used for synthetic/front route QA renders.")
    ap.add_argument("--motion-fields", default="translation,rotation,neck_pose,jaw_pose,eyes_pose,expr")
    ap.add_argument("--side-motion-npz", default="", help="Optional FLAME npz used for non-front GA side/context route QA renders.")
    ap.add_argument("--side-motion-fields", default="translation,rotation,neck_pose,jaw_pose,eyes_pose,expr")
    ap.add_argument("--maps", default="tgt_geo,add_splat,tgt_app,src_pres,surf_cover,uncertain_region,composite")
    ap.add_argument("--white_background", action="store_true", default=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    clean_route_render_dir(out_dir)
    gaussians, scene = load_gaussian_model(args)
    n = int(gaussians.get_xyz.shape[0])
    maps = load_maps(args.route_dir, n)
    selected_maps = [m for m in str(args.maps).split(",") if m]

    mv_items, selected_timestep = build_ga_scene_multiview_items(scene, args)
    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    bg = torch.tensor([1.0, 1.0, 1.0] if args.white_background else [0.0, 0.0, 0.0], device="cuda")
    extra_front = bool(str(args.ga_mv_extra_front_camera_json or '').strip())
    front_ids = set(parse_list(args.ga_mv_front_camera_ids))
    active_motion_role = None
    copied_front_motion = {}
    copied_side_motion = {}

    all_images = []
    outputs = {}
    for map_name in selected_maps:
        if map_name == "composite":
            title, color = MAP_SPECS[map_name]
            rgb = composite_colors(maps)
        else:
            if map_name not in maps:
                continue
            title, color = MAP_SPECS[map_name]
            rgb = scalar_colors(maps[map_name], color)
        apply_route_color(gaussians, rgb)
        row = []
        for idx, (name, cam, _gt, _conf, _meta) in enumerate(mv_items):
            if args.motion_npz or args.side_motion_npz:
                wanted_role = 'front'
                if args.side_motion_npz:
                    wanted_role = 'front' if route_item_is_front(idx, name, extra_front, front_ids) else 'side'
                if wanted_role != active_motion_role:
                    if wanted_role == 'side':
                        copied_side_motion = apply_single_motion_npz(gaussians, args.side_motion_npz, args.side_motion_fields)
                    else:
                        copied_front_motion = apply_single_motion_npz(gaussians, args.motion_npz, args.motion_fields)
                    gaussians.select_mesh_by_timestep(int(args.ga_mv_timestep))
                    active_motion_role = wanted_role
            out = render(cam, gaussians, pipe, bg)["render"]
            cam_id = name.split("ga_cam_")[-1].split("_")[0] if "ga_cam_" in name else name
            im = add_label(tensor_to_pil(out), f"{title} / cam {cam_id}")
            row.append(im)
            all_images.append(im)
        row_path = out_dir / f"real_ga_scene_route_{map_name}.png"
        save_grid(row, 1, len(row), row_path)
        outputs[map_name] = str(row_path)

    sheet_path = out_dir / "real_ga_scene_route_sheet.png"
    save_grid(all_images, len(selected_maps), len(mv_items), sheet_path)
    summary = {
        "checkpoint": args.checkpoint,
        "route_dir": args.route_dir,
        "vhap_template_mesh": args.vhap_template_mesh,
        "vhap_param": args.vhap_param,
        "shape_static_only": bool(args.vhap_param),
        "flame_motion_source_dir": args.flame_motion_source_dir,
        "flame_motion_fields": args.flame_motion_fields,
        "ga_mv_camera_ids": args.ga_mv_camera_ids,
        "selected_timestep": int(selected_timestep),
        "sheet": str(sheet_path),
        "outputs": outputs,
        "maps": {k: qstats(v) for k, v in maps.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


class MapRouteRenderBackendError(RuntimeError):
    """Raised when the route-render backend cannot bind exactly."""


REFERENCE_SCRIPT = EMMS_DEPENDENCY_SOURCE_ROOT / (
    "emms-scientific-runtime-v1-adbd99b82822467dc326/ems4d/analysis/"
    "render_route_maps.py"
)
FUNCTION_NAMES = (
    "parse_list",
    "apply_single_motion_npz",
    "route_item_is_front",
    "scalar_colors",
    "blend_route_color",
    "composite_colors",
    "load_maps",
    "qstats",
    "load_gaussian_model",
    "verify_source_timestep_motion",
    "apply_route_color",
    "tensor_to_pil",
    "add_label",
    "save_grid",
    "clean_route_render_dir",
    "main",
)


def run(argv: Sequence[str] | None = None) -> int:
    from emma.algorithms.editability.adapters.multiview import (
        install_canonical_multiview,
    )
    from emma.algorithms.editability.adapters.multiview_dependencies import (
        install_multiview_dependencies,
    )
    from emma.algorithms.editability.adapters.renderer import install_model_loader
    from emma.algorithms.editability.adapters.stage import (
        install_exact_stage,
        load_reference_stage,
        run_stage,
    )

    native_stage = sys.modules[__name__]
    detached, reference_path, stage_argv = load_reference_stage(
        argv, REFERENCE_SCRIPT, "_emms_detached_route_render", MapRouteRenderBackendError,
    )
    install_multiview_dependencies(detached)
    install_canonical_multiview(detached)
    dependency_names = (
        "argparse", "json", "Path", "SimpleNamespace", "np", "torch", "nn", "Image",
        "ImageDraw", "ImageFont", "MAP_SPECS", "OUTPUT_ROOT", "render",
        "apply_external_flame_motion_fields", "build_ga_scene_multiview_items",
        "load_checkpoint", "replace_flame_shape_static_from_npz",
        "replace_flame_template_with_obj", "build_dummy_args_for_extract", "Scene",
        "FlameGaussianModel", "RGB2SH",
    )
    functions = install_exact_stage(
        native=native_stage,
        detached=detached,
        function_names=FUNCTION_NAMES,
        dependency_names=dependency_names,
        error_type=MapRouteRenderBackendError,
    )
    install_model_loader(detached)
    native_stage.load_gaussian_model = detached.load_gaussian_model
    if (
        inspect.unwrap(functions["main"]).__globals__.get("load_gaussian_model")
        is not detached.load_gaussian_model
    ):
        raise MapRouteRenderBackendError(
            "route-render main model-loader identity mismatch"
        )
    return run_stage(functions["main"], reference_path, stage_argv)

if __name__ == "__main__":
    raise SystemExit(run())
