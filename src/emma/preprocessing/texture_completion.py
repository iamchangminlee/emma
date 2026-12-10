"""Complete the side-view texture on a single FLUX.2 image grid."""
from __future__ import annotations

import argparse
import fcntl
import inspect
from pathlib import Path
from typing import Any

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


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def camera_path(input_dir: Path, cam_id: int) -> Path:
    path = input_dir / f"00000_{cam_id:02d}.png"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def discover_camera_ids(input_dir: Path) -> list[int]:
    ids: list[int] = []
    for path in sorted(input_dir.glob("00000_*.png")):
        try:
            ids.append(int(path.stem.rsplit("_", 1)[-1]))
        except ValueError:
            continue
    if not ids:
        raise RuntimeError(f"No input views matching 00000_*.png found in {input_dir}")
    return ids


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


def call_with_supported_kwargs(fn, kwargs: dict[str, Any]):
    try:
        return fn(**kwargs)
    except TypeError as first_error:
        sig = inspect.signature(fn.__call__ if hasattr(fn, "__call__") else fn)
        if any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
            raise first_error
        supported = {
            name
            for name, p in sig.parameters.items()
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        }
        filtered = {k: v for k, v in kwargs.items() if k in supported}
        try:
            return fn(**filtered)
        except TypeError:
            raise first_error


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
    items: list[tuple[int, Path, Image.Image]],
    tile_size: tuple[int, int],
    padding: int,
    padding_color: tuple[int, int, int],
    cols: int = 4,
) -> tuple[Image.Image, dict[int, tuple[int, int]]]:
    tile_w, tile_h = tile_size
    rows = (len(items) + cols - 1) // cols
    sheet_w = cols * tile_w + (cols - 1) * padding
    sheet_h = rows * tile_h + (rows - 1) * padding
    sheet = Image.new("RGB", (sheet_w, sheet_h), padding_color)
    source_sizes: dict[int, tuple[int, int]] = {}
    for idx, (cam_id, _path, image) in enumerate(items):
        row, col = divmod(idx, cols)
        x = col * (tile_w + padding)
        y = row * (tile_h + padding)
        source_sizes[cam_id] = image.size
        sheet.paste(image.resize((tile_w, tile_h), Image.Resampling.LANCZOS), (x, y))
    return sheet, source_sizes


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


def split_sheet(
    sheet: Image.Image,
    items: list[tuple[int, Path, Image.Image]],
    source_sizes: dict[int, tuple[int, int]],
    output_dir: Path,
    front_id: int,
    tile_size: tuple[int, int],
    padding: int,
    cols: int = 4,
) -> None:
    tile_w, tile_h = tile_size
    for idx, (cam_id, _path, _image) in enumerate(items):
        # The aligned front image is restored by the preprocessing workflow.
        if cam_id == front_id:
            continue
        row, col = divmod(idx, cols)
        x = col * (tile_w + padding)
        y = row * (tile_h + padding)
        tile = sheet.crop((x, y, x + tile_w, y + tile_h)).convert("RGB")
        refined = tile.resize(source_sizes[cam_id], Image.Resampling.LANCZOS)
        path = output_dir / "refined_views" / f"00000_{cam_id:02d}.png"
        refined.save(path)


def complete_texture(args: argparse.Namespace) -> None:
    import torch

    input_dir = args.input_dir
    output_dir = ensure_dir(args.output_dir)
    ensure_dir(output_dir / "refined_views")

    all_ids = discover_camera_ids(input_dir)
    if int(args.front_id) not in all_ids:
        raise FileNotFoundError(input_dir / f"00000_{int(args.front_id):02d}.png")
    front_path = camera_path(input_dir, args.front_id)
    view_ids = [cam_id for cam_id in all_ids if cam_id != args.front_id]
    items = [(args.front_id, front_path, Image.open(front_path).convert("RGB"))]
    items += [
        (cam_id, camera_path(input_dir, cam_id), Image.open(camera_path(input_dir, cam_id)).convert("RGB"))
        for cam_id in view_ids
    ]

    tile_size = (int(args.tile_width), int(args.tile_height))
    padding_color = parse_rgb(args.padding_color)
    source_sizes = {cam_id: image.size for cam_id, _, image in items}

    gen_tile_size, gen_padding = scaled_layout_for_max_area(
        tile_size, int(args.padding), int(args.max_area), len(items)
    )
    gen_sheet, _ = paste_sheet(items, gen_tile_size, gen_padding, padding_color)
    pipe = create_flux2_pipeline(args)
    generator_device = args.device if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=generator_device).manual_seed(int(args.seed))
    result = call_with_supported_kwargs(
        pipe,
        {
            "image": gen_sheet,
            "prompt": args.prompt,
            "seed": int(args.seed),
            "generator": generator,
            "height": gen_sheet.height,
            "width": gen_sheet.width,
            "num_inference_steps": int(args.steps),
            "guidance_scale": float(args.guidance_scale),
            "max_sequence_length": int(args.max_sequence_length),
            "max_area": int(args.max_area),
        },
    )
    raw = result.images[0] if hasattr(result, "images") else result[0]
    split_sheet(raw, items, source_sizes, output_dir, args.front_id, gen_tile_size, gen_padding)


def main() -> None:
    args = parse_args()
    args.load_lock.parent.mkdir(parents=True, exist_ok=True)
    with args.load_lock.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        complete_texture(args)


if __name__ == "__main__":
    main()
