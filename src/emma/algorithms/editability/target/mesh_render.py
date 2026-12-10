"""Qualified mesh-render stage functions."""

from __future__ import annotations

import argparse
import json
import sys
import types
from argparse import ArgumentParser
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw

from emma.algorithms.editability.target.mesh_depth import (
    cpu_camera_from_minicam,
    install_mesh_depth_raster,
    rasterize_mesh_depth_cpu,
)
from emma.paths import EMMS_DEPENDENCY_SOURCE_ROOT

ModelParams = None
OptimizationParams = None
PipelineParams = None
FlameGaussianModel = None
Scene = None
CanonicalMVCTextureRenderer = None
build_ga_scene_multiview_items = None
canonical_mvc_load_textured_obj = None
canonical_mvc_render_textured_mesh = None
load_checkpoint = None
load_rgb_tensor_resized = None
replace_flame_template_with_obj = None
save_image = None


def install_threestudio_stub() -> None:
    key = "threestudio.models.prompt_processors.stable_diffusion_prompt_processor"
    if key in sys.modules:
        return
    ts_mod = types.ModuleType("threestudio")
    ts_models_mod = types.ModuleType("threestudio.models")
    ts_pp_mod = types.ModuleType("threestudio.models.prompt_processors")
    ts_sdp_mod = types.ModuleType(key)

    class StableDiffusionPromptProcessor:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("StableDiffusionPromptProcessor is unavailable in this mesh-render utility")

    ts_sdp_mod.StableDiffusionPromptProcessor = StableDiffusionPromptProcessor
    sys.modules.setdefault("threestudio", ts_mod)
    sys.modules.setdefault("threestudio.models", ts_models_mod)
    sys.modules.setdefault("threestudio.models.prompt_processors", ts_pp_mod)
    sys.modules.setdefault(key, ts_sdp_mod)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render an aligned textured character mesh from GA cameras and write inspection/teacher views. "
            "The front camera tile can be replaced by the trusted stylized front reference."
        )
    )
    parser.add_argument("--source-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--aligned-obj", required=True)
    parser.add_argument(
        "--vhap-param",
        default="",
        help="If set, do not replace the bound mesh OBJ; copy only shape/static_offset from this VHAP tracked_flame_params npz.",
    )
    parser.add_argument(
        "--texture-obj",
        default="",
        help="Textured OBJ used for UV/albedo. Defaults to --aligned-obj.",
    )
    parser.add_argument("--front-image", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--camera-ids", default="0-15")
    parser.add_argument("--front-id", type=int, default=8)
    parser.add_argument("--front-camera-json", default="", help="Optional saved synthetic frontal camera JSON prepended before GA scene cameras.")
    parser.add_argument("--ga-timestep", type=int, default=0)
    parser.add_argument("--motion-npz", default="", help="Optional FLAME npz copied after mesh replacement for the front/single-motion path.")
    parser.add_argument(
        "--motion-fields",
        default="translation,rotation,neck_pose,jaw_pose,eyes_pose,expr",
        help="Comma-separated FLAME fields copied from --motion-npz.",
    )
    parser.add_argument("--side-motion-npz", default="", help="Optional FLAME npz used for non-front GA side/context views only.")
    parser.add_argument(
        "--side-motion-fields",
        default="translation,rotation,neck_pose,jaw_pose,eyes_pose,expr",
        help="Comma-separated FLAME fields copied from --side-motion-npz.",
    )
    parser.add_argument("--use-front-reference", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--spp", type=int, default=1)
    parser.add_argument(
        "--expected-view-count",
        type=int,
        default=0,
        help="Fail unless the resolved camera list has this exact size; zero disables the check.",
    )
    return parser.parse_args()


def build_ga_args(args: argparse.Namespace):
    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    argv = [
        "--source_path",
        args.source_path,
        "--model_path",
        str(Path(args.output_dir) / "_tmp_model"),
        "--white_background",
        "--eval",
        "--bind_to_mesh",
    ]
    ga_args = parser.parse_args(argv)
    ga_args.checkpoint = args.checkpoint
    ga_args.different_data = True
    ga_args.vhap_template_mesh = args.aligned_obj
    ga_args.vhap_template_zero_shape_static = True
    ga_args.vhap_template_zero_motion = True
    ga_args.mv_camera_source = "ga_scene"
    ga_args.ga_mv_camera_ids = args.camera_ids
    ga_args.ga_mv_timestep = int(args.ga_timestep)
    ga_args.ga_mv_front_gt_path = args.front_image
    ga_args.ga_mv_extra_front_camera_json = str(args.front_camera_json or "")
    if ga_args.ga_mv_extra_front_camera_json:
        ga_args.ga_mv_front_camera_ids = ""
        ga_args.canonical_mvc_front_indices = ""
    else:
        ga_args.ga_mv_front_camera_ids = str(args.front_id)
        ga_args.canonical_mvc_front_indices = str(args.front_id)
    ga_args.white_background = True
    Path(ga_args.model_path).mkdir(parents=True, exist_ok=True)
    return ga_args, lp.extract(ga_args), op.extract(ga_args), pp.extract(ga_args)


def pil_from_tensor(rgb: torch.Tensor) -> Image.Image:
    arr = (rgb.detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255.0 + 0.5).astype("uint8")
    return Image.fromarray(arr, mode="RGB")


def depth_to_rgb(depth: np.ndarray) -> Image.Image:
    valid = np.isfinite(depth)
    if not valid.any():
        vis = np.zeros(depth.shape, dtype=np.uint8)
        return Image.fromarray(vis, mode="L").convert("RGB")
    finite = depth[valid].astype(np.float32)
    lo = float(np.percentile(finite, 1.0))
    hi = float(np.percentile(finite, 99.0))
    if hi <= lo:
        hi = lo + 1e-6
    norm = np.zeros(depth.shape, dtype=np.float32)
    norm[valid] = np.clip((depth[valid] - lo) / (hi - lo), 0.0, 1.0)
    # Depth visualization uses brighter values for closer geometry.
    inv = np.zeros_like(norm)
    inv[valid] = 1.0 - norm[valid]
    vis = np.clip(inv * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(vis, mode="L").convert("RGB")


@torch.no_grad()
def copy_shape_static_from_vhap(gaussians: FlameGaussianModel, npz_path: str) -> dict[str, float]:
    data = np.load(npz_path)
    copied: dict[str, float] = {}
    for key in ("shape", "static_offset"):
        if key not in data or key not in gaussians.flame_param:
            continue
        target = gaussians.flame_param[key]
        value = torch.from_numpy(data[key]).to(device=target.device, dtype=target.dtype)
        if value.dim() == target.dim() and value.shape[0] == 1:
            value = value[0]
        if value.dim() == target.dim() - 1:
            if tuple(value.shape) != tuple(target.shape[1:]):
                raise RuntimeError(f"{key} shape mismatch: npz {tuple(value.shape)} vs target {tuple(target.shape[1:])}")
            gaussians.flame_param[key] = value.unsqueeze(0).expand(target.shape[0], *value.shape).clone()
        elif value.shape == target.shape:
            gaussians.flame_param[key] = value.clone()
        else:
            raise RuntimeError(f"{key} shape mismatch: npz {tuple(value.shape)} vs target {tuple(target.shape)}")
        copied[key] = float(torch.linalg.vector_norm(value).detach().cpu())
    if gaussians.flame_param_orig is not None:
        gaussians.flame_param_orig = {k: v.detach().clone() for k, v in gaussians.flame_param.items()}
    gaussians.select_mesh_by_timestep(0)
    return copied


@torch.no_grad()
def apply_single_motion_npz(gaussians: FlameGaussianModel, npz_path: str, fields: str) -> dict[str, float]:
    if not npz_path:
        return {}
    data = np.load(npz_path)
    selected = [field.strip() for field in str(fields).split(",") if field.strip()]
    valid = {"translation", "rotation", "neck_pose", "jaw_pose", "eyes_pose", "expr"}
    unknown = sorted(set(selected) - valid)
    if unknown:
        raise ValueError(f"Unknown motion fields: {unknown}; valid={sorted(valid)}")
    copied: dict[str, float] = {}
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


def make_contact_sheet(paths: list[Path], out_path: Path, title: str) -> None:
    images = [Image.open(path).convert("RGB") for path in paths]
    tile_w, tile_h = 160, 234
    cols = 4
    rows = max(1, (len(images) + cols - 1) // cols)
    margin = 30
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h + margin), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), title, fill=(0, 0, 0))
    for idx, image in enumerate(images):
        row, col = divmod(idx, cols)
        x = col * tile_w
        y = margin + row * tile_h
        sheet.paste(image.resize((tile_w, tile_h), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 5, y + 5), f"{idx:02d}", fill=(0, 0, 0))
    sheet.save(out_path)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    mesh_render_dir = out_dir / "_mesh_rendered"
    alpha_dir = out_dir / "_mesh_alpha"
    depth_dir = out_dir / "_mesh_depth"
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh_render_dir.mkdir(parents=True, exist_ok=True)
    alpha_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    # Numbered renders are a replace-set. Clear only files owned by this
    # utility so a previous wider camera set cannot survive as stale views.
    for directory in (out_dir, mesh_render_dir, alpha_dir, depth_dir):
        for stale in directory.glob("00000_*.png"):
            stale.unlink()
    for stale in depth_dir.glob("00000_*.npy"):
        stale.unlink()

    ga_args, dataset, opt, _pipe = build_ga_args(args)
    gaussians = FlameGaussianModel(dataset.sh_degree, dataset.disable_flame_static_offset, dataset.not_finetune_flame_params)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    load_checkpoint(gaussians, opt, args.checkpoint, different_data=True)
    copied_shape_static = {}
    if args.vhap_param:
        copied_shape_static = copy_shape_static_from_vhap(gaussians, args.vhap_param)
    else:
        replace_flame_template_with_obj(
            gaussians,
            args.aligned_obj,
            zero_shape_and_static_offset=True,
            zero_motion=True,
        )
    copied_motion = apply_single_motion_npz(gaussians, args.motion_npz, args.motion_fields)
    copied_side_motion = {}
    active_motion_role = "front"
    gaussians.select_mesh_by_timestep(int(args.ga_timestep))

    mv_items, _ = build_ga_scene_multiview_items(scene, ga_args)
    if int(args.expected_view_count) > 0 and len(mv_items) != int(args.expected_view_count):
        raise RuntimeError(
            f"resolved view count {len(mv_items)} != expected {args.expected_view_count}"
        )
    texture_obj = args.texture_obj or args.aligned_obj
    textured_mesh = canonical_mvc_load_textured_obj(texture_obj, device=gaussians._xyz.device)
    textured_mesh.auto_normal()
    renderer = CanonicalMVCTextureRenderer()

    written_paths: list[Path] = []
    alpha_paths: list[Path] = []
    depth_paths: list[Path] = []
    render_paths: list[Path] = []
    for idx, (_name, cam, _gt, _pose, _conf) in enumerate(mv_items):
        if args.side_motion_npz:
            wanted_role = "front" if idx == int(args.front_id) else "side"
            if wanted_role != active_motion_role:
                if wanted_role == "front":
                    copied_motion = apply_single_motion_npz(gaussians, args.motion_npz, args.motion_fields)
                else:
                    copied_side_motion = apply_single_motion_npz(gaussians, args.side_motion_npz, args.side_motion_fields)
                gaussians.select_mesh_by_timestep(int(args.ga_timestep))
                active_motion_role = wanted_role
        pkg = canonical_mvc_render_textured_mesh(
            renderer,
            textured_mesh,
            gaussians,
            cam,
            bg_white=True,
            spp=max(1, int(args.spp)),
            use_obj_vertices=False,
            camera_mode="current",
        )
        rgb = pkg["rgb"].detach().float().cpu().clamp(0, 1)
        alpha = pkg["alpha"].detach().float().cpu().clamp(0, 1)

        mesh_path = mesh_render_dir / f"00000_{idx:02d}.png"
        alpha_path = alpha_dir / f"00000_{idx:02d}.png"
        depth_path = depth_dir / f"00000_{idx:02d}.png"
        save_image(rgb, mesh_path)
        save_image(alpha.repeat(3, 1, 1), alpha_path)

        verts = gaussians.verts
        if torch.is_tensor(verts):
            verts_np = verts.squeeze(0).detach().cpu().numpy().astype(np.float32)
        else:
            verts_np = np.asarray(verts, dtype=np.float32)
            if verts_np.ndim == 3:
                verts_np = verts_np.squeeze(0)
        faces_np = gaussians.faces.detach().long().cpu().numpy().astype(np.int64)
        if faces_np.ndim == 3:
            faces_np = faces_np.squeeze(0)
        depth_np = rasterize_mesh_depth_cpu(verts_np, faces_np, cpu_camera_from_minicam(cam))
        np.save(depth_dir / f"00000_{idx:02d}.npy", depth_np)
        depth_to_rgb(depth_np).save(depth_path)

        render_paths.append(mesh_path)
        alpha_paths.append(alpha_path)
        depth_paths.append(depth_path)

        out_path = out_dir / f"00000_{idx:02d}.png"
        if idx == int(args.front_id) and args.use_front_reference:
            front = load_rgb_tensor_resized(args.front_image, cam.image_width, cam.image_height)
            save_image(front.detach().float().cpu().clamp(0, 1), out_path)
        else:
            save_image(rgb, out_path)
        written_paths.append(out_path)

    if int(args.expected_view_count) > 0:
        expected = int(args.expected_view_count)
        groups = {
            "teacher": written_paths,
            "mesh_rgb": render_paths,
            "mesh_alpha": alpha_paths,
            "mesh_depth": depth_paths,
        }
        for label, paths in groups.items():
            if len(paths) != expected or any(not path.is_file() for path in paths):
                raise RuntimeError(
                    f"{label} render set is incomplete: {len(paths)} != {expected}"
                )

    make_contact_sheet(written_paths, out_dir / "input_contact_sheet.png", "mesh teacher views: front reference + mesh-rendered side views")
    make_contact_sheet(render_paths, out_dir / "mesh_render_contact_sheet.png", "Textured aligned mesh rendered by GA cameras")
    make_contact_sheet(alpha_paths, out_dir / "mesh_alpha_contact_sheet.png", "Aligned mesh alpha rendered by GA cameras")
    make_contact_sheet(depth_paths, out_dir / "mesh_depth_contact_sheet.png", "Aligned mesh inverse depth rendered by GA cameras")

    metadata = {
        "source_path": args.source_path,
        "checkpoint": args.checkpoint,
        "aligned_obj": args.aligned_obj,
        "vhap_param": args.vhap_param,
        "shape_static_only": bool(args.vhap_param),
        "copied_shape_static_norms": copied_shape_static,
        "texture_obj": texture_obj,
        "front_image": args.front_image,
        "front_id": int(args.front_id),
        "front_camera_json": str(args.front_camera_json or ""),
        "camera_ids": args.camera_ids,
        "resolved_view_count": len(written_paths),
        "expected_view_count": int(args.expected_view_count),
        "ga_timestep": int(args.ga_timestep),
        "motion_npz": args.motion_npz,
        "motion_fields": args.motion_fields,
        "copied_motion_norms": copied_motion,
        "side_motion_npz": args.side_motion_npz,
        "side_motion_fields": args.side_motion_fields,
        "copied_side_motion_norms": copied_side_motion,
        "use_front_reference": bool(args.use_front_reference),
        "depth_dir": str(depth_dir),
        "output_dir": str(out_dir),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[mesh-flux-input] wrote {len(written_paths)} images to {out_dir}")
    print(f"[mesh-flux-input] contact sheet: {out_dir / 'input_contact_sheet.png'}")


class MapMeshRenderBackendError(RuntimeError):
    """Raised when the mesh-render backend cannot bind exactly."""


REFERENCE_SCRIPT = EMMS_DEPENDENCY_SOURCE_ROOT / (
    "emms-scientific-runtime-v1-adbd99b82822467dc326/ems4d/tools/"
    "render_mesh_views.py"
)
FUNCTION_NAMES = (
    "install_threestudio_stub",
    "parse_args",
    "build_ga_args",
    "pil_from_tensor",
    "depth_to_rgb",
    "copy_shape_static_from_vhap",
    "apply_single_motion_npz",
    "make_contact_sheet",
    "main",
)


def run(argv: Sequence[str] | None = None) -> int:
    from emma.algorithms.editability.adapters.multiview import (
        install_canonical_multiview,
    )
    from emma.algorithms.editability.adapters.multiview_dependencies import (
        install_mesh_dependencies,
        install_multiview_dependencies,
    )
    from emma.algorithms.editability.adapters.stage import (
        install_exact_stage,
        load_reference_stage,
        run_stage,
    )

    native_stage = sys.modules[__name__]
    detached, reference_path, stage_argv = load_reference_stage(
        argv, REFERENCE_SCRIPT, "_emms_detached_mesh_render", MapMeshRenderBackendError,
    )
    install_multiview_dependencies(detached)
    install_canonical_multiview(detached)
    install_mesh_depth_raster(detached)
    install_mesh_dependencies(detached)
    dependency_names = (
        "argparse", "json", "sys", "types", "ArgumentParser", "Path", "np", "torch",
        "Image", "ImageDraw", "ModelParams", "OptimizationParams", "PipelineParams",
        "FlameGaussianModel", "Scene", "CanonicalMVCTextureRenderer",
        "build_ga_scene_multiview_items", "canonical_mvc_load_textured_obj",
        "canonical_mvc_render_textured_mesh", "cpu_camera_from_minicam", "load_checkpoint",
        "load_rgb_tensor_resized", "rasterize_mesh_depth_cpu",
        "replace_flame_template_with_obj", "save_image",
    )
    functions = install_exact_stage(
        native=native_stage,
        detached=detached,
        function_names=FUNCTION_NAMES,
        dependency_names=dependency_names,
        error_type=MapMeshRenderBackendError,
    )
    return run_stage(functions["main"], reference_path, stage_argv)

if __name__ == "__main__":
    raise SystemExit(run())
