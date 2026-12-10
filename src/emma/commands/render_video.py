"""Render an exported EMMA avatar to a three-view MP4."""

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from emma.commands.export import front_view, read_camera, render_frame, run_renderer

DEFAULT_MOVIE = "animation.mp4"


def cameras(model, front):
    """Orbit the calibrated camera about the head, keeping the original middle view."""
    import torch
    from emma.algorithms.morphing.optimizer.views.target_center import get_target_center
    from emma.rendering.camera_geometry import build_minicam_from_c2w, install_minicam

    install_minicam(type(front))
    model.select_mesh_by_timestep(0)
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
    from emma.rendering.model_loader import FlameGaussianModel
    from emma.runtime.media_runtime import verify_media_runtime

    ffmpeg = verify_media_runtime()["ffmpeg"]["path"]
    model = FlameGaussianModel(3, n_shape=300)
    model.load_ply(str(avatar / "point_cloud.ply"), has_target=False)
    if model.num_timesteps < 1:
        raise ValueError("the avatar contains no animation frames")
    views = cameras(model, front_view(camera))
    size = f"{3 * camera['width']}x{camera['height']}"
    cmd = [ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size,
           "-framerate", str(fps), "-i", "pipe:0", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
           "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-threads", "4", str(movie)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        with process.stdin as stream:
            for t in range(model.num_timesteps):
                frame = torch.cat([render_frame(model, view, t) for view in views], dim=2)
                pixels = frame.mul(255).add_(0.5).byte().permute(1, 2, 0)
                stream.write(pixels.cpu().numpy().tobytes())
        if process.wait():
            raise RuntimeError("could not encode the animation")


def main(argv=None):
    p = argparse.ArgumentParser(prog="emma render-video", description=__doc__)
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
            status = run_renderer("emma.commands.render_video", [avatar, camera, staged, str(args.fps)],
                                  gpu=args.gpu, run_id="viewer", output_root=Path(tmp))
            if status:
                return status
            os.link(staged, output)
    except (OSError, ValueError, RuntimeError) as error:
        p.error(str(error))
    print(f"Saved {output}")
    return 0


if __name__ == "__main__":
    import torch
    avatar, camera_file, output = map(Path, sys.argv[1:4])
    fps = int(sys.argv[4])
    data = read_camera(camera_file)
    with torch.no_grad():
        encode(avatar, data, output, fps)
