from __future__ import annotations

import argparse
from pathlib import Path

from emma.preprocessing.tools.texture import (
    apply_single_motion_npz,
    fitted_views,
)
from local_renderer import Renderer as CanonicalMVCTextureRenderer
from optimization_full_gs_confidence_canonical_mvc import (
    canonical_mvc_load_textured_obj,
    canonical_mvc_render_textured_mesh,
    load_rgb_tensor_resized,
)
from torchvision.utils import save_image


def parse_args():
    parser = argparse.ArgumentParser(description="Render side views for texture completion.")
    for option in (
        "source-path",
        "checkpoint",
        "vhap-param",
        "texture-obj",
        "front-image",
        "output-dir",
        "camera-ids",
        "front-camera-json",
        "motion-npz",
        "motion-fields",
        "side-motion-npz",
    ):
        parser.add_argument(f"--{option}", required=True)
    parser.add_argument("--front-id", type=int, required=True)
    parser.add_argument("--ga-timestep", type=int, required=True)
    parser.add_argument("--use-front-reference", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--expected-view-count", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Only checker masks use side-view alpha. The portrait is always restored separately.
    if not args.use_front_reference:
        (out_dir / "_mesh_alpha").mkdir(exist_ok=True)
    gaussians, cameras = fitted_views(args, args.camera_ids)
    if len(cameras) != args.expected_view_count:
        raise RuntimeError(f"resolved view count {len(cameras)} != expected {args.expected_view_count}")
    textured_mesh = canonical_mvc_load_textured_obj(args.texture_obj, device=gaussians._xyz.device)
    textured_mesh.auto_normal()
    renderer = CanonicalMVCTextureRenderer()

    for idx, cam in enumerate(cameras):
        # The synthetic front is always first. All scene views share a single rigid pose.
        if idx == 1:
            apply_single_motion_npz(gaussians, args.side_motion_npz, args.motion_fields)
            gaussians.select_mesh_by_timestep(args.ga_timestep)
        if args.use_front_reference and idx == args.front_id:
            portrait = load_rgb_tensor_resized(args.front_image, cam.image_width, cam.image_height)
            save_image(portrait.detach().float().cpu().clamp(0, 1), out_dir / f"00000_{idx:02d}.png")
            continue
        pkg = canonical_mvc_render_textured_mesh(
            renderer,
            textured_mesh,
            gaussians,
            cam,
            bg_white=True,
            spp=1,
            use_obj_vertices=False,
            camera_mode="current",
        )
        name = f"00000_{idx:02d}.png"
        if not args.use_front_reference and idx != args.front_id:
            alpha = pkg["alpha"].detach().float().cpu().clamp(0, 1)
            save_image(alpha.repeat(3, 1, 1), out_dir / "_mesh_alpha" / name)
        save_image(pkg["rgb"].detach().float().cpu().clamp(0, 1), out_dir / name)


if __name__ == "__main__":
    main()
