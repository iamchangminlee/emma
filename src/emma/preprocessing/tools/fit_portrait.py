"""Fit the masked portrait with VHAP and export its calibrated front view."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image
from rembg import new_session, remove


def prepare_frame(args, frames: Path) -> None:
    rgb = Image.open(args.image).convert("RGB")
    mask = remove(rgb.convert("RGBA"), session=new_session("u2net")).getchannel("A")
    alpha = np.asarray(mask, dtype=np.float32)[..., None] / 255.0
    white = np.asarray(rgb, dtype=np.float32) * alpha + 255.0 * (1.0 - alpha)
    stem = f"{args.sequence}_000000"
    rgb_on_white = np.clip(white, 0, 255).astype(np.uint8)
    Image.fromarray(rgb_on_white).save(frames / f"{stem}.png")
    mask.save(frames / f"{stem}_matting.png")

    # VHAP composites the quantized tracking frame a second time for alignment.
    coverage = np.asarray(mask)[..., None] / 255
    front = coverage * rgb_on_white + (1 - coverage) * 255
    Image.fromarray(front.astype(np.uint8)).save(args.tmp_root / "front.png")

    (frames / "depth_maps").mkdir()
    (frames / "normal_maps").mkdir()
    for name in ("depth.png", "depth_mask.png"):
        shutil.copyfile(args.depth_normal / name, frames / "depth_maps" / name)
    shutil.copyfile(args.depth_normal / "dsine_normal.npy", frames / "normal_maps/dsine_normal.npy")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", required=True)
    for name in ("image", "tmp-root", "output-root", "init-flame-param", "depth-normal"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for weight in ("photo-depth", "photo-normal", "reg-offset-lap", "reg-offset-rigid"):
        parser.add_argument(f"--w-{weight}", type=float, required=True)
    args = parser.parse_args()
    if not args.sequence or args.sequence in (".", "..") or Path(args.sequence).name != args.sequence:
        parser.error("expected a single sequence name")
    if not args.init_flame_param.is_file():
        raise FileNotFoundError(args.init_flame_param)

    frames = args.tmp_root / args.sequence
    tracks = args.output_root / args.sequence
    for directory in (frames, tracks):
        directory.mkdir(parents=True, exist_ok=False)
    prepare_frame(args, frames)

    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(Path.cwd()), os.environ["PYTHONPATH"])))
    subprocess.run([
        sys.executable, "-m", "vhap.img_track",
        "--data.root_folder", frames, "--exp.output_folder", tracks, "--data.sequence", args.sequence,
        "--model.flame_params_path", args.init_flame_param,
        "--data.use_depth_map", "--data.depth_map_folder", "depth_maps", "--data.depth_map_suffix", "png",
        "--data.use_normal_map", "--data.normal_map_folder", "normal_maps", "--data.normal_map_suffix", "npy",
        "--w.photo_depth", str(args.w_photo_depth), "--w.photo_normal", str(args.w_photo_normal),
        "--w.reg_offset_lap", str(args.w_reg_offset_lap), "--w.reg_offset_rigid", str(args.w_reg_offset_rigid),
    ], check=True, env=env)


if __name__ == "__main__":
    main()
