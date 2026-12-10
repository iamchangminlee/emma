"""Train a head-only source checkpoint using a prepared GaussianAvatars UNION scene."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys


def check_union(scene: Path) -> int:
    if not (scene / "canonical_flame_param.npz").is_file():
        raise ValueError(f"missing canonical FLAME parameters in {scene}")
    images = set()
    files = set()
    for split in ("train", "val", "test"):
        frames = json.loads((scene / f"transforms_{split}.json").read_text())["frames"]
        if not isinstance(frames, list) or not frames:
            raise ValueError(f"empty camera split: {split}")
        for frame in frames:
            images.add(frame["file_path"])
            files.update(frame[key] for key in ("file_path", "fg_mask_path", "flame_param_path"))
    for name in sorted(files):
        if Path(name).is_absolute() or not (scene / name).is_file():
            raise ValueError(f"missing or nonportable UNION input: {name}")
    return len(images)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="emma train-source", description=__doc__)
    parser.add_argument("--ga", required=True, type=Path, help="GaussianAvatars source checkout")
    parser.add_argument("--python", default=sys.executable, type=Path, help="GaussianAvatars interpreter")
    parser.add_argument("--scene", required=True, type=Path, help="clothing-masked UNION10 scene")
    parser.add_argument("--output", required=True, type=Path, help="new model directory")
    parser.add_argument("--plan", action="store_true", help="check all scene files and print the command")
    args = parser.parse_args(argv)
    ga, scene, output = (path.resolve() for path in (args.ga, args.scene, args.output))
    python = args.python.absolute()
    if not python.is_file() or not (ga / "train.py").is_file():
        parser.error("provide a GaussianAvatars checkout and its installed Python interpreter")
    try:
        count = check_union(scene)
        command = [str(python), "train.py", "-s", str(scene), "-m", str(output),
                   "--eval", "--bind_to_mesh", "--white_background",
                   "--iterations", "600000", "--interval", "60000"]
        print(f"{count} source images\n{shlex.join(command)}", flush=True)
        if args.plan:
            return 0
        output.mkdir(parents=True, exist_ok=False)
        subprocess.run(command, cwd=ga, check=True)
        checkpoint = output / "chkpnt600000.pth"
        if not checkpoint.is_file() or not checkpoint.stat().st_size:
            raise ValueError(f"training did not produce {checkpoint}")
        print(checkpoint)
    except (KeyError, TypeError, ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"emma train-source: {error}\n")
    return 0
