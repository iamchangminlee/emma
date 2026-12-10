"""Acquire and verify the model files used by the Linux release before installation."""

import argparse
import bz2
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

if __package__:
    from .install_runtime import LOCKS, MANUAL_DOWNLOADS, apply_source_edits, check_manual_downloads, digest, flame_original, print_download_links
else:
    from install_runtime import LOCKS, MANUAL_DOWNLOADS, apply_source_edits, check_manual_downloads, digest, flame_original, print_download_links


def provider(name):
    if name.startswith("flux2/"):
        return "https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/resolve/8e4154e4c94c6eb08644d0761d404e1c28d325c2/" + name.removeprefix("flux2/")
    if name == "ga/head_template_mesh.obj":
        return "https://raw.githubusercontent.com/ShenhanQian/GaussianAvatars/29b0021308d45c6dce0b522044a4893e189c7a23/flame_model/assets/flame/head_template_mesh.obj"
    if name.startswith("flame/") and not name.endswith(".pkl"):
        return "https://raw.githubusercontent.com/ShenhanQian/VHAP/6e1e770e221d3c3d24498719308d21bd9e6e4c27/asset/" + name
    return {
        "dsine.pt": "https://huggingface.co/camenduru/DSINE/resolve/eb7c7991e19351cef4ead99811fc1117595b6bff/dsine.pt",
        "tf_efficientnet_b5_ap-9e82fae8.pth": "https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/tf_efficientnet_b5_ap-9e82fae8.pth",
        "model.safetensors": "https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/resolve/5426e4f0f36572d16453bbda7a8389317b1bef99/model.safetensors",
        "u2net.onnx": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx",
        "shape_predictor_68_face_landmarks.dat": "https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2",
    }.get(Path(name).name)


def fetch(root, item, check):
    name = item["source"]
    dest = root / name
    if dest.is_file():
        if digest(dest) == item["sha256"]: return
        raise ValueError(f"existing file has the wrong checksum: {dest}")
    url = item.get("url") or provider(name)
    if check or url is None:
        raise ValueError(f"supply {dest} (see docs/install.md)")
    original = flame_original(name)
    local = root / original if original and (root / original).is_file() else None
    request = Request(url, headers={"User-Agent": "EMMA-model-installer"})
    if url.startswith("https://huggingface.co/") and os.environ.get("HF_TOKEN"):
        request.add_unredirected_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
        path = Path(temp.name)
        try:
            with (local.open("rb") if local else urlopen(request, timeout=120)) as response:
                if url.endswith(".bz2"):
                    with bz2.BZ2File(response) as src:
                        shutil.copyfileobj(src, temp, 4 << 20)
                else:
                    shutil.copyfileobj(response, temp, 4 << 20)
            temp.flush()
            apply_source_edits(path, name)
            if digest(path) != item["sha256"]:
                raise ValueError(f"unexpected checksum for {name}")
            path.replace(dest)
        except ValueError as error:
            if local:
                raise ValueError(f"{error}. Download {local} from {url}") from error
            raise
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify your local files without downloading")
    mode.add_argument("--links", action="store_true", help="show provider links and save locations, then exit")
    args = p.parse_args()
    assets = json.loads((LOCKS / "resources.json").read_text())
    if args.links:
        print_download_links(args.models, assets)
        p.exit()
    if not args.models:
        p.error("provide --models DIRECTORY or use --links to see the download instructions")
    try:
        check_manual_downloads(args.models, assets)
    except (ValueError, OSError) as error:
        p.exit(2, f"{error}\n")
    errors = []
    for model in assets["models"]:
        try:
            if model["source"] not in MANUAL_DOWNLOADS:
                fetch(args.models, model, args.check)
            print("OK", model["source"], flush=True)
        except (ValueError, OSError) as error:
            errors.append(f"{model['source']}: {error}")
    if errors:
        p.exit(2, "\n".join(errors) + "\n")
