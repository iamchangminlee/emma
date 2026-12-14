"""Render the fitted FLAME mesh from the calibrated alignment camera."""

import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from emma.preprocessing.tools.texture import fitted_views
import nvdiffrast.torch as dr
from emma.rendering.mesh import MeshProjection
from optimization_full_gs_confidence_canonical_mvc import canonical_mvc_load_textured_obj


@torch.no_grad()
def render_front(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gaussians, (camera,) = fitted_views(args)
    mesh = canonical_mvc_load_textured_obj(args.texture_obj, device=gaussians._xyz.device)
    view = MeshProjection(dr.RasterizeCudaContext(), mesh, gaussians.verts, camera)
    for name, image in (
        ("mesh_texture_render_00.png", view.rgb(mesh.albedo)),
        ("bound_mesh_alpha_00.png", view.alpha.repeat(3, 1, 1)),
    ):
        save_image(image.detach().float().cpu().clamp(0, 1), args.output_dir / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source-path", "checkpoint", "vhap-param", "texture-obj",
                   "front-camera-json", "motion-npz", "motion-fields"):
        parser.add_argument(f"--{option}", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ga-timestep", type=int, required=True)
    render_front(parser.parse_args())
