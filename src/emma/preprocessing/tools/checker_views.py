"""Build the fixed image-space checker guides used for FLUX2 completion."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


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
    binary = (raw_update.astype(np.uint8) * 255)
    mask_texture = output / "binary_mask_texture.png"
    Image.fromarray(binary).convert("RGB").save(mask_texture)
    _write_mask_obj(
        Path(args.base_obj), output / "binary_mask_mesh.obj", mask_texture
    )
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


def compose_views(args: argparse.Namespace) -> None:
    base_dir = Path(args.base_dir)
    render_dir = Path(args.mask_render_dir)
    alpha_dir = render_dir / "_mesh_alpha"
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tone = _style_tone(Path(args.style_tone_image))
    tone_luma = max(float(0.2126 * tone[0] + 0.7152 * tone[1] + 0.0722 * tone[2]), 1e-4)
    dark = _rgb(args.checker_dark)
    light = _rgb(args.checker_light)
    view_ids = [int(path.stem.rsplit("_", 1)[-1]) for path in sorted(base_dir.glob("00000_*.png"))]
    if not view_ids:
        raise RuntimeError(f"no input views under {base_dir}")
    for camera in view_ids:
        name = f"00000_{camera:02d}.png"
        base = Image.open(base_dir / name).convert("RGB")
        output_path = output / name
        if camera == args.front_id:
            base.save(output_path)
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
            underpaint[mask] = (
                underpaint[mask] * (1.0 - args.checker_alpha) + checker[mask] * args.checker_alpha
            )
            Image.fromarray(np.clip(underpaint, 0, 255).astype(np.uint8)).save(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-mask")
    prepare.add_argument("--base-obj", required=True)
    prepare.add_argument("--base-texture", required=True)
    prepare.add_argument("--update-mask", required=True)
    prepare.add_argument("--output-dir", required=True)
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

