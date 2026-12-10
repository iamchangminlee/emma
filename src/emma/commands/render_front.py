"""Render the source portrait at frame zero and save its exact camera."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from emma.commands.edit import source_checkpoint, validate_scene
from emma.commands.export import front_view, read_camera, render_frame, run_renderer
from emma.paths import EMMS_DATA_ROOT


def render_source(checkpoint, scene, camera, output):
    import torch
    from torchvision.utils import save_image
    from emma.evaluation.model_loader_v4 import load_gaussian_model
    from emma.evaluation.protocol import EXACT_MOTION_FIELDS
    from emma.evaluation.render import _zero_dynamic_offsets

    with torch.no_grad():
        model, _ = load_gaussian_model(SimpleNamespace(
            source_path=str(scene), checkpoint=str(checkpoint), out_dir=str(output.parent),
            vhap_template_mesh="", flame_motion_source_dir=str(scene / "flame_param"),
            flame_motion_fields=",".join(EXACT_MOTION_FIELDS),
        ))
        _zero_dynamic_offsets(model, 1)
        image = render_frame(model, front_view(read_camera(camera)), 0)
        save_image(image, output)


def main(argv=None):
    p = argparse.ArgumentParser(prog="emma render-front", description=__doc__)
    p.add_argument("--avatar", type=Path, default=EMMS_DATA_ROOT / "avatar", help="input folder (default: work/avatar)")
    p.add_argument("--camera-index", type=int, help="override automatic selection from the calibrated rig")
    p.add_argument("--output-dir", type=Path, help="write the image and camera here instead of the avatar folder")
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args(argv)
    if args.gpu < 0:
        p.error("--gpu must be non-negative")
    avatar = args.avatar.absolute()
    scene = avatar / "scene"
    out = (args.output_dir or avatar).absolute()
    image = out / "front.png"
    camera = out / "front_camera.json"
    try:
        checkpoint = source_checkpoint(avatar)
        validate_scene(scene)
        if os.path.lexists(image):
            p.error(f"{image} already exists. Choose a new --output-dir to render another view.")
        if os.path.lexists(camera) and args.camera_index is not None:
            p.error(f"{camera} already exists. Choose a new --output-dir to use another camera.")
        out.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out) as tmp:
            stage = Path(tmp)
            calibration = camera
            if not os.path.lexists(camera):
                from tools.front_camera import front_camera
                data = front_camera(scene, args.camera_index, 0)
                calibration = stage / camera.name
                calibration.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
            data = read_camera(calibration)
            if data.get("timestep", 0) != 0:
                p.error("EMMA fits frame zero. Use a frame-zero camera.")
            print(f"Using {data.get('name', camera)} at {data['width']} × {data['height']}", flush=True)
            status = run_renderer("emma.commands.render_front", [checkpoint, scene, calibration, stage / image.name],
                                  gpu=args.gpu, run_id="render-front", output_root=stage)
            if status:
                return status
            if calibration != camera:
                os.link(calibration, camera)
            os.link(stage / image.name, image)
        print(f"Portrait: {image}\nCamera: {camera}\nStylize the portrait without cropping or resizing it.")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        p.error(str(error))
    return 0


if __name__ == "__main__":
    render_source(*map(Path, sys.argv[1:]))
