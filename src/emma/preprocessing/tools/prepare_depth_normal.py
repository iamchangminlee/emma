"""Create the fixed Depth Anything V2 and DSINE targets from one target PNG."""

from __future__ import annotations

import argparse
from argparse import Namespace
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from emma.runtime.preprocess_assets import verify_preprocess_assets


def build_parser() -> argparse.ArgumentParser:
    assets = verify_preprocess_assets()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--depth-model", type=Path, default=assets.depth_model)
    parser.add_argument("--dsine-root", type=Path, default=assets.dsine_root)
    parser.add_argument("--dsine-ckpt", type=Path, default=assets.dsine_checkpoint)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mask-white-thr", type=int, default=12)
    return parser


def _dsine_arguments() -> Namespace:
    """Exact exp001_cvpr2024 inference fields without its training-side writes."""

    return Namespace(
        NNET_architecture="v02",
        NNET_output_dim=3,
        NNET_output_type="R",
        NNET_feature_dim=64,
        NNET_hidden_dim=64,
        NNET_encoder_B=5,
        NNET_decoder_NF=2048,
        NNET_decoder_BN=False,
        NNET_decoder_down=8,
        NNET_learned_upsampling=True,
        NRN_prop_ps=5,
        NRN_num_iter_train=5,
        NRN_num_iter_test=5,
        NRN_ray_relu=True,
    )


def save_depth_anything(
    image: Image.Image, output: Path, model: Path, device: str
) -> None:
    from transformers import pipeline

    pipe_device = -1
    if device.startswith("cuda"):
        pipe_device = int(device.split(":", 1)[1]) if ":" in device else 0
    estimator = pipeline(
        "depth-estimation",
        model=str(model),
        device=pipe_device,
        local_files_only=True,
    )
    prediction = estimator(image)["depth"].convert("L")
    depth = np.asarray(prediction).astype(np.float32)
    depth = (depth - depth.min()) / max(float(depth.max() - depth.min()), 1e-6)
    Image.fromarray(np.clip(depth * 255.0, 0, 255).astype(np.uint8)).save(output)


def save_foreground_mask(image: Image.Image, output: Path, threshold: int) -> None:
    rgb = np.asarray(image.convert("RGB")).astype(np.int16)
    mask = (np.abs(rgb - 255).max(axis=-1) > threshold).astype(np.uint8) * 255
    Image.fromarray(mask).save(output)


def save_dsine_normal(
    image: Image.Image,
    output_array: Path,
    output_preview: Path,
    *,
    dsine_root: Path,
    checkpoint: Path,
    device: str,
) -> None:
    import torch
    import torch.nn.functional as functional
    from torchvision import transforms

    if str(dsine_root) not in sys.path:
        sys.path.insert(0, str(dsine_root))
    import utils.utils as dsine_utils
    from models.dsine.v02 import DSINE_v02
    from utils.projection import intrins_from_fov

    torch_device = torch.device(device)
    if torch_device.type == "cuda":
        torch.cuda.set_device(torch_device.index or 0)
    model = DSINE_v02(_dsine_arguments()).to(torch_device)
    model = dsine_utils.load_checkpoint(str(checkpoint), model)
    model.eval()

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    rgb = np.asarray(image.convert("RGB")).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(torch_device)
    _, _, height, width = tensor.shape
    padding = dsine_utils.get_padding(height, width)
    tensor = functional.pad(tensor, padding, mode="constant", value=0.0)
    tensor = normalize(tensor)

    intrinsics = intrins_from_fov(
        new_fov=60.0, H=height, W=width, device=torch_device
    ).unsqueeze(0)
    intrinsics[:, 0, 2] += padding[0]
    intrinsics[:, 1, 2] += padding[2]
    with torch.inference_mode():
        prediction = model(tensor, intrins=intrinsics)[-1]
        prediction = prediction[
            :,
            :,
            padding[2] : padding[2] + height,
            padding[0] : padding[0] + width,
        ]
    normal = (
        prediction[0].detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
    )
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
    np.save(output_array, normal)
    preview = np.clip((normal * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(preview).save(output_preview)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for path in (args.image, args.depth_model, args.dsine_root, args.dsine_ckpt):
        if not path.exists() or path.is_symlink():
            raise FileNotFoundError(path)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    image = Image.open(args.image).convert("RGB")
    image.save(args.out_dir / "input_preview.png")
    save_depth_anything(
        image, args.out_dir / "depth.png", args.depth_model, args.device
    )
    save_foreground_mask(
        image, args.out_dir / "depth_mask.png", args.mask_white_thr
    )
    save_dsine_normal(
        image,
        args.out_dir / "dsine_normal.npy",
        args.out_dir / "dsine_normal.png",
        dsine_root=args.dsine_root,
        checkpoint=args.dsine_ckpt,
        device=args.device,
    )
    print(f"[EMMS-PREPROCESS] depth-normal={args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

