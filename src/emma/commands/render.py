"""Render the neutral source portrait and save its exact camera."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from emma.commands.export import front_view, read_camera, render_frame, run_renderer
from emma.paths import EMMS_DATA_ROOT


def render_source(checkpoint, scene, camera, output):
    import torch
    from torchvision.utils import save_image

    from emma.inputs.animation import EXACT_MOTION_FIELDS
    from emma.rendering.model import load_gaussian_model

    with torch.no_grad():
        model, _ = load_gaussian_model(
            source_path=str(scene), checkpoint=str(checkpoint), out_dir=str(output.parent),
        )
        # Match the optimization portrait. Frame zero supplies the identity and camera only.
        for field in EXACT_MOTION_FIELDS:
            model.flame_param[field][0].zero_()
        if "dynamic_offset" in model.flame_param:
            model.flame_param["dynamic_offset"][0].zero_()
        model.select_mesh_by_timestep(0)
        image = render_frame(model, front_view(read_camera(camera)))
        save_image(image, output)


def render_front(argv=None):
    from emma.commands.edit import source_checkpoint, validate_scene

    p = argparse.ArgumentParser(prog="emma render-front", description="Render the neutral source portrait and save its exact camera.")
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
            status = run_renderer("emma.commands.render", ["front", checkpoint, scene, calibration, stage / image.name],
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


DEFAULT_MOVIE = "animation.mp4"


def cameras(model, front):
    """Orbit the calibrated camera about the head, keeping the original middle view."""
    import torch

    from emma.algorithms.morphing.optimizer.views.cameras import get_target_center
    from emma.rendering.camera_geometry import build_minicam_from_c2w

    center = get_target_center(model)
    pose = torch.linalg.inv(front.world_view_transform.T)

    def orbit(degrees):
        angle = math.radians(degrees)
        c, s = math.cos(angle), math.sin(angle)
        rotation = pose.new_tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        view = pose.clone()
        view[:3, :3] = rotation @ pose[:3, :3]
        view[:3, 3] = center + rotation @ (pose[:3, 3] - center)
        return build_minicam_from_c2w(view, front.image_width, front.image_height,
                                      front.FoVx, front.FoVy, front, timestep=0)

    return orbit(-30), front, orbit(30)


def encode(avatar, camera, movie, fps):
    import torch

    from emma.rendering.model import FlameGaussianModel
    from emma.runtime.media_runtime import ffmpeg_path

    ffmpeg = str(ffmpeg_path())
    model = FlameGaussianModel(3, n_shape=300)
    model.load_ply(str(avatar / "point_cloud.ply"), has_target=False)
    if model.num_timesteps < 1:
        raise ValueError("the avatar contains no animation frames")
    size = f"{3 * camera['width']}x{camera['height']}"
    cmd = [ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size,
           "-framerate", str(fps), "-i", "pipe:0", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
           "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-threads", "4", str(movie)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        with process.stdin as stream:
            for t in range(model.num_timesteps):
                model.select_mesh_by_timestep(t)
                if t == 0:
                    # Keep the first frame's orbit center fixed for the whole sequence.
                    views = cameras(model, front_view(camera))
                frame = torch.cat([render_frame(model, view) for view in views], dim=2)
                pixels = frame.mul(255).add_(0.5).byte().permute(1, 2, 0)
                stream.write(pixels.cpu().numpy().tobytes())
        if process.wait():
            raise RuntimeError("could not encode the animation")


def render_video(argv=None):
    p = argparse.ArgumentParser(prog="emma render-video", description="Render an exported EMMA avatar to a three-view MP4.")
    p.add_argument("--avatar", type=Path, required=True, help="export folder containing PLY and FLAME data")
    p.add_argument("--front-camera", type=Path, help="original front camera for older exports")
    p.add_argument("--fps", default=25, type=int, help="playback frames per second (default: 25)")
    p.add_argument("--output", type=Path, help=f"new MP4 file (default: avatar/{DEFAULT_MOVIE})")
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args(argv)
    avatar = args.avatar.absolute()
    camera = (args.front_camera or avatar / "front_camera.json").absolute()
    output = (args.output or avatar / DEFAULT_MOVIE).absolute()
    if args.gpu < 0 or args.fps < 1:
        p.error("provide a non-negative GPU index and positive frame rate")
    for name in ("point_cloud.ply", "flame_param.npz"):
        if not (avatar / name).is_file():
            p.error(f"missing {avatar / name}. Use the exported avatar directory.")
    if not camera.is_file():
        p.error("missing front_camera.json. Pass --front-camera with the camera used for the edit.")
    if output.suffix != ".mp4" or os.path.lexists(output):
        p.error(f"choose a new .mp4 path with --output. Existing files are preserved: {output}")
    try:
        read_camera(camera)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            staged = Path(tmp) / output.name
            status = run_renderer("emma.commands.render", ["video", avatar, camera, staged, str(args.fps)],
                                  gpu=args.gpu, run_id="viewer", output_root=Path(tmp))
            if status:
                return status
            os.link(staged, output)
    except (OSError, ValueError, RuntimeError) as error:
        p.error(str(error))
    print(f"Saved {output}")
    return 0


def render_animation(arguments):
    import torch

    avatar, camera_file, output = map(Path, arguments[:3])
    fps = int(arguments[3])
    data = read_camera(camera_file)
    with torch.no_grad():
        encode(avatar, data, output, fps)

if __name__ == "__main__":
    mode, *arguments = sys.argv[1:]
    if mode == "front":
        render_source(*map(Path, arguments))
    elif mode == "video":
        render_animation(arguments)
    else:
        raise SystemExit(f"unknown render mode: {mode}")
