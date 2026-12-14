"""Complete the side-view texture on a single FLUX.2 image grid."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input-dir", "output-dir", "model-id", "front-image"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("seed", "steps", "max-area", "tile-width", "tile-height", "padding"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--guidance-scale", type=float, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--offload", choices=("model", "sequential"), required=True)
    return parser.parse_args()


def load_views(front: Path, input_dir: Path) -> list[tuple[int, Image.Image]]:
    if not front.is_file():
        raise FileNotFoundError(front)
    with Image.open(front) as image:
        views = [(0, image.convert("RGB"))]
    for index in range(1, 17):
        with Image.open(input_dir / f"00000_{index:02d}.png") as image:
            views.append((index, image.convert("RGB")))
    return views


def create_flux2_pipeline(args):
    import torch
    from diffusers import Flux2KleinPipeline

    if not args.model_id.is_dir():
        raise FileNotFoundError(f"FLUX.2 model directory does not exist: {args.model_id}")
    pipe = Flux2KleinPipeline.from_pretrained(
        str(args.model_id),
        torch_dtype=torch.bfloat16,
        disable_mmap=False,
    )
    if args.offload == "sequential":
        pipe.enable_sequential_cpu_offload(device="cuda")
    else:
        pipe.enable_model_cpu_offload()
    return pipe


def paste_sheet(
    views: list[tuple[int, Image.Image]],
    tile_size: tuple[int, int],
    padding: int,
    cols: int = 4,
) -> Image.Image:
    tile_w, tile_h = tile_size
    rows = (len(views) + cols - 1) // cols
    sheet_w = cols * tile_w + (cols - 1) * padding
    sheet_h = rows * tile_h + (rows - 1) * padding
    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    for index, (_, image) in enumerate(views):
        row, col = divmod(index, cols)
        xy = col * (tile_w + padding), row * (tile_h + padding)
        sheet.paste(image.resize(tile_size, Image.Resampling.LANCZOS), xy)
    return sheet


def scaled_layout_for_max_area(
    tile_size: tuple[int, int],
    padding: int,
    max_area: int,
    count: int,
    cols: int = 4,
) -> tuple[tuple[int, int], int]:
    tile_w, tile_h = tile_size
    rows = (count + cols - 1) // cols
    if max_area <= 0:
        return tile_size, padding
    sheet_w = cols * tile_w + (cols - 1) * padding
    sheet_h = rows * tile_h + (rows - 1) * padding
    if sheet_w * sheet_h <= max_area:
        return tile_size, padding

    scale = (max_area / float(sheet_w * sheet_h)) ** 0.5
    target_aspect = tile_w / float(tile_h)
    center_w = max(1, int(tile_w * scale))
    center_h = max(1, int(tile_h * scale))
    best: tuple[float, int, int, int] | None = None
    for gen_pad in range(0, padding + 1):
        for gen_w in range(max(1, center_w - 48), min(tile_w, center_w + 48) + 1):
            for gen_h in range(max(1, center_h - 64), min(tile_h, center_h + 64) + 1):
                width = cols * gen_w + (cols - 1) * gen_pad
                height = rows * gen_h + (rows - 1) * gen_pad
                area = width * height
                if area > max_area or width % 16 != 0 or height % 16 != 0:
                    continue
                aspect_error = abs((gen_w / float(gen_h)) - target_aspect)
                scale_error = abs(gen_pad - int(round(padding * scale))) / max(1, padding)
                score = (area / float(max_area)) - 100.0 * aspect_error - 0.01 * scale_error
                if best is None or score > best[0]:
                    best = (score, gen_w, gen_h, gen_pad)
    if best is not None:
        _, gen_w, gen_h, gen_pad = best
        return (gen_w, gen_h), gen_pad

    gen_w = max(1, int(tile_w * scale))
    gen_h = max(1, int(tile_h * scale))
    gen_pad = max(0, int(padding * scale))
    while (cols * gen_w + (cols - 1) * gen_pad) * (rows * gen_h + (rows - 1) * gen_pad) > max_area:
        if gen_pad > 0:
            gen_pad -= 1
        elif gen_w >= gen_h and gen_w > 1:
            gen_w -= 1
        elif gen_h > 1:
            gen_h -= 1
        else:
            break
    return (gen_w, gen_h), gen_pad


def save_side_views(
    sheet: Image.Image,
    views: list[tuple[int, Image.Image]],
    output_dir: Path,
    tile_size: tuple[int, int],
    padding: int,
    cols: int = 4,
) -> None:
    tile_w, tile_h = tile_size
    for index, (camera, original) in enumerate(views[1:], start=1):
        row, col = divmod(index, cols)
        x = col * (tile_w + padding)
        y = row * (tile_h + padding)
        tile = sheet.crop((x, y, x + tile_w, y + tile_h)).convert("RGB")
        refined = tile.resize(original.size, Image.Resampling.LANCZOS)
        refined.save(output_dir / f"00000_{camera:02d}.png")


def complete_texture(args: argparse.Namespace) -> None:
    import torch

    output_dir = args.output_dir / "refined_views"
    views = load_views(args.front_image, args.input_dir)
    tile_size, padding = scaled_layout_for_max_area(
        (args.tile_width, args.tile_height), args.padding, args.max_area, len(views)
    )
    sheet = paste_sheet(views, tile_size, padding)

    pipe = create_flux2_pipeline(args)
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    result = pipe(
        image=sheet,
        prompt=args.prompt,
        generator=generator,
        height=sheet.height,
        width=sheet.width,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        max_sequence_length=512,
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    save_side_views(result.images[0], views, output_dir, tile_size, padding)


if __name__ == "__main__":
    complete_texture(parse_args())
