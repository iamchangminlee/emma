"""Build the fixed image-space checker guides used for FLUX2 completion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _rgb(text: str) -> np.ndarray:
    value = np.asarray([int(item) for item in text.split(",")], dtype=np.float32)
    if value.shape != (3,) or np.any(value < 0) or np.any(value > 255):
        raise ValueError(f"invalid RGB value: {text!r}")
    return value


def _write_mask_obj(source: Path, output: Path, texture: Path) -> None:
    lines: list[str] = []
    replaced = False
    material = output.with_suffix(".mtl")
    for line in source.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("mtllib "):
            lines.append(f"mtllib {material.name}")
            replaced = True
        else:
            lines.append(line)
    if not replaced:
        lines.insert(0, f"mtllib {material.name}")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    material.write_text(
        f"newmtl Material\nmap_Kd {texture.name}\n", encoding="utf-8"
    )


def prepare_mask(args: argparse.Namespace) -> None:
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    texture = Image.open(args.base_texture).convert("RGB")
    width, height = texture.size
    update_image = Image.open(args.update_mask).convert("L")
    if update_image.size != texture.size:
        update_image = update_image.resize(texture.size, Image.Resampling.BILINEAR)
    raw_update = np.asarray(update_image, dtype=np.float32) > 127
    protected = np.zeros((height, width), dtype=bool)
    if args.protect_mask:
        protect_image = Image.open(args.protect_mask).convert("L")
        if protect_image.size != texture.size:
            protect_image = protect_image.resize(texture.size, Image.Resampling.BILINEAR)
        protected = np.asarray(protect_image, dtype=np.float32) > 127
    update = raw_update & ~protected

    binary = np.zeros((height, width, 3), dtype=np.uint8)
    binary[update] = 255
    mask_texture = output / "binary_mask_texture.png"
    Image.fromarray(binary).save(mask_texture)

    base = np.asarray(texture, dtype=np.float32)
    overlay = base.copy()
    overlay[update] = overlay[update] * 0.25 + np.asarray(
        [80, 220, 255], dtype=np.float32
    ) * 0.75
    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(
        output / "binary_mask_uv_overlay.png"
    )
    Image.fromarray(raw_update.astype(np.uint8) * 255, mode="L").save(
        output / "raw_update_mask.png"
    )
    Image.fromarray(update.astype(np.uint8) * 255, mode="L").save(
        output / "effective_update_mask.png"
    )
    if protected.any():
        protect_overlay = base.copy()
        protect_overlay[protected] = (
            protect_overlay[protected] * 0.35
            + np.asarray([255, 40, 40], dtype=np.float32) * 0.65
        )
        Image.fromarray(np.clip(protect_overlay, 0, 255).astype(np.uint8)).save(
            output / "face_protect_uv_overlay.png"
        )

    yy, xx = np.indices((height, width))
    grid = ((xx // args.checker_size + yy // args.checker_size) % 2).astype(bool)
    dark = _rgb(args.checker_dark).astype(np.uint8)
    light = _rgb(args.checker_light).astype(np.uint8)
    checker = np.zeros((height, width, 3), dtype=np.uint8)
    checker[update & grid] = light
    checker[update & ~grid] = dark
    checker_overlay = base.copy()
    checker_overlay[update] = (
        checker_overlay[update] * 0.35 + checker[update].astype(np.float32) * 0.65
    )
    Image.fromarray(np.clip(checker_overlay, 0, 255).astype(np.uint8)).save(
        output / "checker_uv_preview_only.png"
    )
    _write_mask_obj(
        Path(args.base_obj), output / "binary_mask_mesh.obj", mask_texture
    )
    summary = {
        "texture_size": [width, height],
        "raw_update_texels": int(raw_update.sum()),
        "face_protected_texels": int((raw_update & protected).sum()),
        "update_texels": int(update.sum()),
        "face_protect_mask": str(args.protect_mask or ""),
        "marker_space": "image_space_checker_inside_rendered_uv_mask",
        "checker_size": args.checker_size,
        "checker_dark": dark.tolist(),
        "checker_light": light.tolist(),
    }
    (output / "checker_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


def _style_tone(path: Path) -> np.ndarray:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    maximum = rgb.max(axis=-1)
    saturation = maximum - rgb.min(axis=-1)
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    foreground = (maximum < 0.94) & (luma > 0.22) & (luma < 0.86)
    samples = rgb[foreground & (saturation > 0.025)]
    if samples.shape[0] < 200:
        samples = rgb[foreground]
    if samples.shape[0] == 0:
        samples = rgb.reshape(-1, 3)
    sample_luma = (
        0.2126 * samples[:, 0]
        + 0.7152 * samples[:, 1]
        + 0.0722 * samples[:, 2]
    )
    low, high = np.percentile(sample_luma, [25, 75])
    keep = (sample_luma >= low) & (sample_luma <= high)
    if keep.sum() > 100:
        samples = samples[keep]
    return np.clip(np.median(samples, axis=0) * 255.0, 0.0, 255.0)


def _outline(mask: np.ndarray, width: int) -> np.ndarray:
    if width <= 0:
        return np.zeros_like(mask, dtype=bool)
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    kernel = max(3, width if width % 2 else width + 1)
    dilated = np.asarray(image.filter(ImageFilter.MaxFilter(kernel))) > 127
    eroded = np.asarray(image.filter(ImageFilter.MinFilter(kernel))) > 127
    return dilated & ~eroded


def _sheet(paths: list[Path], output: Path, title: str) -> None:
    tile_width, tile_height, padding, columns = 220, 320, 10, 4
    rows = max(1, (len(paths) + columns - 1) // columns)
    canvas = Image.new(
        "RGB",
        (
            columns * tile_width + (columns - 1) * padding,
            rows * tile_height + (rows - 1) * padding + 28,
        ),
        (255, 255, 255),
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), title, fill=(0, 0, 0))
    for index, path in enumerate(paths):
        image = Image.open(path).convert("RGB").resize(
            (tile_width, tile_height), Image.Resampling.LANCZOS
        )
        x = (index % columns) * (tile_width + padding)
        y = 28 + (index // columns) * (tile_height + padding)
        canvas.paste(image, (x, y))
        draw.text((x + 6, y + 6), f"cam {index:02d}", fill=(0, 0, 0))
    canvas.save(output)


def compose_views(args: argparse.Namespace) -> None:
    base_dir = Path(args.base_dir)
    render_dir = Path(args.mask_render_dir)
    alpha_dir = render_dir / "_mesh_alpha"
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    mask_debug = output / "_checker_overlay_mask"
    outline_debug = output / "_checker_outline_mask"
    tone_debug = output / "_tone_underpaint"
    for directory in (mask_debug, outline_debug, tone_debug):
        directory.mkdir(exist_ok=True)

    tone = _style_tone(Path(args.style_tone_image))
    tone_luma = max(float(0.2126 * tone[0] + 0.7152 * tone[1] + 0.0722 * tone[2]), 1e-4)
    dark = _rgb(args.checker_dark)
    light = _rgb(args.checker_light)
    outline_color = _rgb(args.outline_color)
    view_ids = [int(path.stem.rsplit("_", 1)[-1]) for path in sorted(base_dir.glob("00000_*.png"))]
    if not view_ids:
        raise RuntimeError(f"no input views under {base_dir}")
    outputs: list[Path] = []
    masks: list[Path] = []
    outlines: list[Path] = []
    tones: list[Path] = []
    for camera in view_ids:
        name = f"00000_{camera:02d}.png"
        base = Image.open(base_dir / name).convert("RGB")
        output_path = output / name
        mask_path = mask_debug / name
        outline_path = outline_debug / name
        tone_path = tone_debug / name
        if camera == args.front_id:
            base.save(output_path)
            empty = np.zeros((base.height, base.width, 3), dtype=np.uint8)
            Image.fromarray(empty).save(mask_path)
            Image.fromarray(empty).save(outline_path)
            base.save(tone_path)
        else:
            rendered = Image.open(render_dir / name).convert("RGB").resize(
                base.size, Image.Resampling.BILINEAR
            )
            alpha_path = alpha_dir / name
            if not alpha_path.is_file():
                raise FileNotFoundError(alpha_path)
            alpha = Image.open(alpha_path).convert("L").resize(
                base.size, Image.Resampling.BILINEAR
            )
            base_array = np.asarray(base, dtype=np.float32)
            rendered_array = np.asarray(rendered, dtype=np.float32)
            alpha_array = np.asarray(alpha, dtype=np.float32) / 255.0
            mask = (rendered_array.max(axis=-1) > args.present_threshold) & (
                alpha_array > 0.04
            )
            outline = _outline(mask, args.outline_width)
            yy, xx = np.indices(mask.shape)
            grid = ((xx // args.checker_size + yy // args.checker_size) % 2).astype(bool)
            checker = np.where(grid[..., None], light, dark)
            luma = (
                0.2126 * base_array[..., 0]
                + 0.7152 * base_array[..., 1]
                + 0.0722 * base_array[..., 2]
            )
            toned = np.clip(tone.reshape(1, 1, 3) * (luma[..., None] / tone_luma), 0, 255)
            underpaint = base_array.copy()
            underpaint[mask] = (
                underpaint[mask] * (1.0 - args.underpaint_alpha)
                + toned[mask] * args.underpaint_alpha
            )
            Image.fromarray(np.clip(underpaint, 0, 255).astype(np.uint8)).save(tone_path)
            result = underpaint.copy()
            result[mask] = result[mask] * (1.0 - args.checker_alpha) + checker[mask] * args.checker_alpha
            result[outline] = result[outline] * 0.25 + outline_color * 0.75
            Image.fromarray(np.clip(result, 0, 255).astype(np.uint8)).save(output_path)
            mask_image = np.zeros((*mask.shape, 3), dtype=np.uint8)
            mask_image[mask] = 255
            Image.fromarray(mask_image).save(mask_path)
            outline_image = np.zeros((*outline.shape, 3), dtype=np.uint8)
            outline_image[outline] = 255
            Image.fromarray(outline_image).save(outline_path)
        outputs.append(output_path)
        masks.append(mask_path)
        outlines.append(outline_path)
        tones.append(tone_path)

    _sheet(tones, output / "tone_underpaint_contact_sheet.png", "style-tone underpaint inside rendered UV mask")
    _sheet(outputs, output / "checker_mask_input_contact_sheet.png", "style-tone underpaint + image-space checker inside rendered UV mask")
    _sheet(masks, output / "binary_mask_render_contact_sheet.png", "rendered binary UV update mask")
    _sheet(outlines, output / "checker_outline_contact_sheet.png", "optional outline of rendered UV update mask")
    front_name = f"00000_{args.front_id:02d}.png"
    front_before = np.asarray(Image.open(base_dir / front_name).convert("RGB"), dtype=np.int16)
    front_after = np.asarray(Image.open(output / front_name).convert("RGB"), dtype=np.int16)
    difference = np.abs(front_before - front_after)
    summary = {
        "front_id": args.front_id,
        "view_ids": view_ids,
        "front_tile_policy": "exact_copy_from_clean_input_no_checker_no_outline",
        "front_tile_maxdiff": int(difference.max()),
        "front_tile_changed_pixels": int((difference.max(axis=-1) > 0).sum()),
        "checker_alpha": args.checker_alpha,
        "checker_size": args.checker_size,
        "checker_outline_width": args.outline_width,
        "checker_present_threshold": args.present_threshold,
        "underpaint_alpha": args.underpaint_alpha,
        "style_tone_image": str(args.style_tone_image),
        "style_tone_rgb": [float(value) for value in tone],
    }
    (output / "checker_overlay_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    if summary["front_tile_maxdiff"] or summary["front_tile_changed_pixels"]:
        raise RuntimeError("front checker tile changed")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-mask")
    prepare.add_argument("--base-obj", required=True)
    prepare.add_argument("--base-texture", required=True)
    prepare.add_argument("--update-mask", required=True)
    prepare.add_argument("--protect-mask", default="")
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument("--checker-size", type=int, default=28)
    prepare.add_argument("--checker-dark", default="105,105,105")
    prepare.add_argument("--checker-light", default="235,235,235")
    prepare.set_defaults(handler=prepare_mask)

    compose = commands.add_parser("compose-views")
    compose.add_argument("--base-dir", required=True)
    compose.add_argument("--mask-render-dir", required=True)
    compose.add_argument("--output-dir", required=True)
    compose.add_argument("--style-tone-image", required=True)
    compose.add_argument("--front-id", type=int, default=0)
    compose.add_argument("--checker-size", type=int, default=28)
    compose.add_argument("--checker-alpha", type=float, default=0.28)
    compose.add_argument("--checker-dark", default="105,105,105")
    compose.add_argument("--checker-light", default="235,235,235")
    compose.add_argument("--outline-width", type=int, default=0)
    compose.add_argument("--outline-color", default="28,28,28")
    compose.add_argument("--present-threshold", type=float, default=112.0)
    compose.add_argument("--underpaint-alpha", type=float, default=0.92)
    compose.set_defaults(handler=compose_views)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.handler(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

