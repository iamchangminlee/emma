#!/usr/bin/env python3
"""Compose the fixed step-by-step target-preprocess review sheet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an auditable step-by-step sheet for the head-only final candidate.")
    parser.add_argument("--sample", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--step", action="append", nargs=3, metavar=("INDEX", "LABEL", "IMAGE"), required=True)
    return parser.parse_args()


def fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (255, 255, 255))
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    steps: list[dict[str, str]] = []
    for index, label, value in args.step:
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(path)
        steps.append({"index": index, "label": label, "image": str(path)})

    tile_w, tile_h, label_h = 720, 720, 48
    columns = 2
    rows = (len(steps) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile_w, rows * (tile_h + label_h) + 54), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 18), f"{args.sample}: preprocess_headonly_final candidate, ordered stage outputs", fill=(0, 0, 0))
    for item_index, item in enumerate(steps):
        row, column = divmod(item_index, columns)
        x = column * tile_w
        y = 54 + row * (tile_h + label_h)
        draw.text((x + 10, y + 15), f"{item['index']}  {item['label']}", fill=(0, 0, 0))
        canvas.paste(fit(Image.open(item["image"]), (tile_w, tile_h)), (x, y + label_h))

    sheet = output / "step_by_step_overview.png"
    canvas.save(sheet)
    payload = {
        "sample": args.sample,
        "definition": "Ordered outputs from the isolated preprocess_headonly_final candidate.",
        "steps": steps,
        "overview": str(sheet),
    }
    (output / "step_outputs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
