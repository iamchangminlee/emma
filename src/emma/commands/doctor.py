"""Check the installed EMMA software and assets without a subject or run ID."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from emma.paths import EMMS_FINAL_PREFIX


def _verify_python():
    python = EMMS_FINAL_PREFIX / "bin" / "python"
    if not python.is_file() or EMMS_FINAL_PREFIX.is_symlink():
        raise RuntimeError(f"the installed EMMA Python is missing: {python}")
    if Path(sys.executable).resolve() != python.resolve():
        raise RuntimeError(f"run this check with the installed EMMA Python: {python}")


def main(argv=None):
    from emma.preprocessing.process import build_ga_environment, build_vhap_environment
    from emma.runtime.dependency_lock import verify_scientific_dependencies
    from emma.runtime.captured_environment import (
        verify_flux2_runtime,
        verify_ga_preprocess_runtime,
        verify_vhap_preprocess_runtime,
    )
    from emma.runtime.preprocess_assets import verify_preprocess_assets
    from emma.runtime.scientific_smoke import run_scientific_smoke
    from emma.runtime.release import verify_release

    parser = argparse.ArgumentParser(prog="emma doctor", description=__doc__)
    parser.add_argument("--gpu", type=int, help="also run the CUDA import and nearest-neighbor check")
    args = parser.parse_args(argv)
    try:
        for name, check in (("core Python", _verify_python), ("EMMA source release", verify_release),
                            ("scientific dependencies", verify_scientific_dependencies),
                            ("GA Python", verify_ga_preprocess_runtime), ("VHAP Python", verify_vhap_preprocess_runtime),
                            ("FLUX Python", verify_flux2_runtime), ("preprocessing models", verify_preprocess_assets)):
            check()
            print(f"OK  {name}", flush=True)
        if args.gpu is not None:
            run_scientific_smoke(gpu=args.gpu)
            base = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
            for label, runtime, environment, probe in (
                ("GA OpenCV", verify_ga_preprocess_runtime(), build_ga_environment, "import cv2"),
                ("VHAP landmark detector", verify_vhap_preprocess_runtime(), build_vhap_environment,
                 "import torch, dlib; dlib.get_frontal_face_detector()"),
            ):
                subprocess.run([str(runtime.python), "-c", probe], env=environment(base, runtime=runtime), check=True)
                print(f"OK  {label}", flush=True)
            print(f"OK  GPU {args.gpu}", flush=True)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"emma doctor: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
