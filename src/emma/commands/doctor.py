"""Check the installed EMMA software and assets without a subject or run ID."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from emma.inputs.face_parser import PARSER_DIR, verify_parser
from emma.paths import EMMA_RESOURCE_ROOT, EMMS_FINAL_PREFIX


def _verify_python():
    python = EMMS_FINAL_PREFIX / "bin" / "python"
    if not python.is_file() or EMMS_FINAL_PREFIX.is_symlink():
        raise RuntimeError(f"the installed EMMA Python is missing: {python}")
    if Path(sys.executable).resolve() != python.resolve():
        raise RuntimeError(f"run this check with the installed EMMA Python: {python}")


def main(argv=None):
    from emma.preprocessing.process import profile_environment
    from emma.runtime.dependency_lock import verify_scientific_dependencies
    from emma.runtime.environments import verify_environment
    from emma.runtime.preprocess_assets import verify_preprocess_assets
    from emma.runtime.gpu import check_gpu
    from emma.runtime.release import matches_release

    parser = argparse.ArgumentParser(prog="emma doctor", description=__doc__)
    parser.add_argument("--gpu", type=int, help="also run the CUDA import and nearest-neighbor check")
    # install_runtime runs before the separate parser download.
    parser.add_argument("--runtime-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        for name, check in (("core Python", _verify_python),
                            ("scientific dependencies", verify_scientific_dependencies),
                            ("preprocessing models", verify_preprocess_assets)):
            check()
            print(f"OK  {name}", flush=True)
        if not args.runtime_only:
            verify_parser(EMMA_RESOURCE_ROOT / PARSER_DIR)
            print("OK  face parser", flush=True)
        print("OK  EMMA source release" if matches_release() else "INFO  EMMA source has local changes", flush=True)
        profiles = {name: verify_environment(name) for name in ("ga", "vhap", "flux")}
        for name in profiles:
            print(f"OK  {name} Python", flush=True)
        if args.gpu is not None:
            check_gpu(gpu=args.gpu)
            base = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
            for name, label, probe in (
                ("ga", "GA OpenCV", "import cv2"),
                ("vhap", "VHAP landmark detector", "import torch, dlib; dlib.get_frontal_face_detector()"),
            ):
                runtime = profiles[name]
                env = profile_environment(base, name, runtime)
                subprocess.run([str(runtime.python), "-c", probe], env=env, check=True)
                print(f"OK  {label}", flush=True)
            print(f"OK  GPU {args.gpu}", flush=True)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"emma doctor: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
