"""Qualified source material-label diagnostic image publishers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def save_label_sheet(out_path: Path, fine: np.ndarray, material: np.ndarray, rgb: np.ndarray) -> None:
    def scalar_tile(arr: np.ndarray, palette: list[tuple[int, int, int]]) -> Image.Image:
        arr = arr.reshape(-1).astype(np.int64)
        side = int(np.ceil(np.sqrt(arr.size)))
        img = np.zeros((side * side, 3), np.uint8) + 255
        for i, v in enumerate(arr):
            img[i] = palette[int(v) % len(palette)]
        return Image.fromarray(img.reshape(side, side, 3), "RGB").resize((300, 300), Image.Resampling.NEAREST)

    fine_palette = [
        (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
        (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 190),
        (0, 128, 128), (230, 190, 255), (170, 110, 40), (255, 250, 200), (128, 0, 0),
        (170, 255, 195), (128, 128, 0), (255, 215, 180), (0, 0, 128), (128, 128, 128),
        (255, 255, 255), (0, 0, 0),
    ]
    material_palette = [
        (189, 140, 120), (160, 120, 100), (205, 125, 95), (55, 42, 35), (80, 80, 150),
        (170, 70, 85), (235, 220, 185), (80, 120, 160), (180, 180, 180),
    ]
    rgb_img = np.clip(rgb.reshape(-1, 3), 0.0, 1.0)
    side = int(np.ceil(np.sqrt(rgb_img.shape[0])))
    rgb_canvas = np.ones((side * side, 3), np.float32)
    rgb_canvas[: rgb_img.shape[0]] = rgb_img
    rgb_tile = Image.fromarray((rgb_canvas.reshape(side, side, 3) * 255).astype(np.uint8), "RGB").resize((300, 300))

    tiles = [("fine FLAME", scalar_tile(fine, fine_palette)), ("material", scalar_tile(material, material_palette)), ("source RGB", rgb_tile)]
    canvas = Image.new("RGB", (300 * len(tiles), 330), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (name, tile) in enumerate(tiles):
        x = i * 300
        draw.text((x + 6, 7), name, fill=(0, 0, 0))
        canvas.paste(tile, (x, 30))
    canvas.save(out_path)


def save_legend(path: Path, names: list[str], colors: list[tuple[int, int, int]]) -> None:
    row_h = 24
    w = 360
    h = row_h * len(names) + 8
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    for i, name in enumerate(names):
        y = 4 + i * row_h
        color = colors[i % len(colors)]
        draw.rectangle((8, y + 3, 28, y + 19), fill=color, outline=(0, 0, 0))
        draw.text((36, y + 4), f"{i}: {name}", fill=(0, 0, 0))
    img.save(path)


__all__ = ["save_label_sheet", "save_legend"]
