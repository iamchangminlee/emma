"""Send front.png and a style prompt to the paid OpenAI Images API."""

import argparse
import base64
from getpass import getpass
from io import BytesIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from emma.commands.export import read_camera
from emma.paths import EMMS_DATA_ROOT, EMMS_SOURCE_ROOT


def api_size(width, height):
    # GPT Image 2 accepts multiples of 16 with an aspect ratio up to 3:1.
    longest = max(width, height)
    if longest > 3 * min(width, height):
        raise ValueError("GPT Image 2 requires an aspect ratio between 1:3 and 3:1")
    scale = 1536 / longest
    return "x".join(str(16 * round(edge * scale / 16)) for edge in (width, height))


def main(argv=None):
    p = argparse.ArgumentParser(prog="emma stylize-front", description=__doc__)
    p.add_argument("--avatar", type=Path, default=EMMS_DATA_ROOT / "avatar", help="input folder (default: work/avatar)")
    p.add_argument("--style", required=True, type=str.strip, help="describe the look, e.g. 'painted clown'")
    p.add_argument("--output", type=Path, default=EMMS_DATA_ROOT / "target.png", help="new PNG (default: work/target.png)")
    args = p.parse_args(argv)
    if not args.style:
        p.error("provide a non-empty style")
    if args.output.suffix.lower() != ".png" or os.path.lexists(args.output):
        p.error("choose a new .png path with --output")

    import requests
    from PIL import Image

    try:
        camera = read_camera(args.avatar / "front_camera.json")
        size = camera["width"], camera["height"]
        resolution = api_size(*size)
        front = args.avatar / "front.png"
        if front.stat().st_size >= 50_000_000:
            p.error("front.png must be smaller than 50 MB")
        portrait = front.read_bytes()
        with Image.open(BytesIO(portrait), formats=["PNG"]) as source:
            if source.size != size:
                p.error("front.png dimensions must match front_camera.json")
            source.verify()
        template = (EMMS_SOURCE_ROOT / "examples/306/prompt.txt").read_text()
        prompt = template.replace("{STYLE}", args.style)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            key = os.environ.get("OPENAI_API_KEY", "").strip()
            if not key and sys.stdin.isatty():
                key = getpass("OpenAI API key (paid image edit): ").strip()
            if not key:
                p.error("set OPENAI_API_KEY or enter a key at the terminal")
            print(f"Sending {front} and the prompt to OpenAI for one paid GPT Image 2 edit.", flush=True)
            response = requests.post(
                "https://api.openai.com/v1/images/edits",
                headers={"Authorization": f"Bearer {key}"},
                files={"image": ("front.png", portrait, "image/png")},
                data={"model": "gpt-image-2", "prompt": prompt, "size": resolution, "output_format": "png"},
                timeout=(10, 600), allow_redirects=False,
            )
            if response.status_code != 200:
                p.error(f"OpenAI image edit failed (HTTP {response.status_code}). Check API access and billing.")
            try:
                encoded = response.json()["data"][0]["b64_json"]
                image = base64.b64decode(encoded, validate=True)
            except (KeyError, IndexError, TypeError, ValueError):
                p.error("OpenAI returned an invalid image response")
            target = Path(tmp) / "target.png"
            with Image.open(BytesIO(image), formats=["PNG"]) as result:
                if f"{result.width}x{result.height}" != resolution:
                    p.error(f"unexpected API image size, expected {resolution}")
                result.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(target)
            os.link(target, args.output)
    except requests.RequestException:
        p.error("OpenAI request failed. Check request usage before retrying to avoid duplicate charges.")
    except (OSError, ValueError, EOFError) as error:
        p.error(str(error))
    print(f"Saved {args.output}. Check identity, pose and framing against {front} before editing.")
    return 0
