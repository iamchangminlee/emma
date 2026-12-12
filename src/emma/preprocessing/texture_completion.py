"""Complete the side-view texture on a single FLUX.2 image grid."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path

from PIL import Image

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refine multi-view 3DGS renders as one FLUX2 contact sheet.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--front-id", type=int, default=8)
    parser.add_argument("--model-id", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bfloat16")
    parser.add_argument("--seed", type=int, default=3308)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--guidance-scale", type=float, default=2.5)
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--max-area", type=int, default=1600000)
    parser.add_argument("--tile-width", type=int, default=336)
    parser.add_argument("--tile-height", type=int, default=488)
    parser.add_argument("--padding", type=int, default=16)
    parser.add_argument("--padding-color", default="255,255,255", help="RGB gutter color, e.g. 255,255,255.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--offload", choices=("model", "sequential"), default="model")
    parser.add_argument(
        "--disable-mmap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Eagerly read Safetensors instead of seek-heavy mmap demand paging.",
    )

    parser.add_argument("--load-lock", type=Path, required=True)
    return parser.parse_args()


def parse_rgb(value: str) -> tuple[int, int, int]:
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 3:
        raise ValueError(f"expected R,G,B color, got {value!r}")
    if any(part < 0 or part > 255 for part in parts):
        raise ValueError(f"RGB values must be in [0, 255], got {value!r}")
    return parts[0], parts[1], parts[2]


def load_views(front: Path, input_dir: Path) -> list[tuple[int, Image.Image]]:
    if not front.is_file():
        raise FileNotFoundError(front)
    # Camera filenames are zero-padded. Keep the reference image in tile zero.
    ordered = [front]
    ordered.extend(path for path in sorted(input_dir.glob("00000_[0-9][0-9]*.png")) if path != front)
    views = []
    for path in ordered:
        suffix = path.stem.rsplit("_", 1)[-1]
        if suffix.isdecimal():
            with Image.open(path) as image:
                views.append((int(suffix), image.convert("RGB")))
    return views


def torch_dtype_from_name(name: str):
    import torch

    key = str(name or "bfloat16").lower()
    if key in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if key in {"fp16", "float16", "half"}:
        return torch.float16
    if key in {"fp32", "float32", "float"}:
        return torch.float32
    raise ValueError(f"Unknown torch dtype: {name}")


def create_flux2_pipeline(args):
    from diffusers import Flux2KleinPipeline

    if not args.model_id.is_dir():
        raise FileNotFoundError(f"FLUX.2 model directory does not exist: {args.model_id}")
    pipe = Flux2KleinPipeline.from_pretrained(
        str(args.model_id),
        torch_dtype=torch_dtype_from_name(args.precision),
        disable_mmap=args.disable_mmap,
    )
    if args.offload == "sequential":
        pipe.enable_sequential_cpu_offload(device=args.device)
    else:
        pipe.enable_model_cpu_offload()
    return pipe


def paste_sheet(
    views: list[tuple[int, Image.Image]],
    tile_size: tuple[int, int],
    padding: int,
    padding_color: tuple[int, int, int],
    cols: int = 4,
) -> Image.Image:
    tile_w, tile_h = tile_size
    rows = (len(views) + cols - 1) // cols
    sheet_w = cols * tile_w + (cols - 1) * padding
    sheet_h = rows * tile_h + (rows - 1) * padding
    sheet = Image.new("RGB", (sheet_w, sheet_h), padding_color)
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
    # Keep the original frontal supervision. The workflow restores it after FLUX.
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
    output_dir.mkdir(parents=True, exist_ok=True)
    front = args.input_dir / f"00000_{args.front_id:02d}.png"
    views = load_views(front, args.input_dir)
    tile_size, padding = scaled_layout_for_max_area(
        (args.tile_width, args.tile_height), args.padding, args.max_area, len(views)
    )
    sheet = paste_sheet(views, tile_size, padding, parse_rgb(args.padding_color))

    pipe = create_flux2_pipeline(args)
    generator_device = args.device if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=generator_device).manual_seed(args.seed)
    result = pipe(
        image=sheet,
        prompt=args.prompt,
        generator=generator,
        height=sheet.height,
        width=sheet.width,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        max_sequence_length=args.max_sequence_length,
    )
    save_side_views(result.images[0], views, output_dir, tile_size, padding)


def main() -> None:
    args = parse_args()
    args.load_lock.parent.mkdir(parents=True, exist_ok=True)
    with args.load_lock.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        complete_texture(args)


if __name__ == "__main__":
    main()
