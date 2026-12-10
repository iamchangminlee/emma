"""Reconstruct the head-only training images for a NeRSemble UNION10 subject."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image


# CIHP IDs in Graphonomy's 20-class model.
CLOTHING = (3, 5, 6, 7, 9, 11, 12, 18, 19)  # glove, upper-cloth, dress, coat, pants, scarf, skirt, shoes
PROTECTED = (1, 2, 4, 13)  # hat, hair, sunglasses, face
FOREGROUND_THRESHOLD = 10
MASK_SMOOTH_RADIUS = 1
ISLAND_MIN_AREA = 3500
ISLAND_LOWER_MARGIN = 12
WEIGHTS_SHA256 = "3b2cd39e4948e2a611c3541eecb87a9f339a80d3b2e77fb01ac52bd478d0c6b2"


def graphonomy(repo, weights):
    import torch

    if not (repo / "networks/deeplab_xception_transfer.py").is_file():
        raise ValueError("--graphonomy must point to the Graphonomy checkout")
    if sha256(weights.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError("expected Graphonomy's CIHP inference.pth (see the training guide)")
    if not torch.cuda.is_available():
        raise RuntimeError("Graphonomy requires a CUDA GPU")
    sys.path.insert(0, str(repo))
    from networks import deeplab_xception_transfer, graph

    net = deeplab_xception_transfer.deeplab_xception_transfer_projection_savemem(
        n_classes=20, hidden_layers=128, source_classes=7)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net.cuda().eval()
    graphs = (graph.preprocess_adj(graph.cihp_graph), graph.preprocess_adj(graph.pascal_graph),
              graph.cihp2pascal_nlp_adj.T)
    adj = [torch.as_tensor(g, dtype=torch.float32, device="cuda")[None, None] for g in graphs]

    @torch.inference_mode()
    def parse(rgb):
        # Original scale only. Pair each BGR frame with its horizontal reflection.
        x = torch.from_numpy(rgb).cuda().permute(2, 0, 1).flip(0).float() * 2 / 255 - 1
        normal, mirror = net(torch.stack((x, x.flip(2))), *adj)
        # Restore the left/right arm, leg and shoe classes before merging scores.
        mirror = mirror[[*range(14), 15, 14, 17, 16, 19, 18]].flip(2)
        return (normal + mirror).argmax(0).byte().cpu().numpy()

    return parse


def head_mask(alpha, labels):
    if alpha.ndim != 2 or alpha.shape != labels.shape:
        raise ValueError("image and foreground mask sizes must match")
    foreground = alpha > FOREGROUND_THRESHOLD
    protected = np.isin(labels, PROTECTED) & foreground
    cloth = np.isin(labels, CLOTHING) & foreground
    diameter = 2 * MASK_SMOOTH_RADIUS + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    cloth = cv2.morphologyEx(cloth.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    remaining = foreground & (~cloth | protected)
    if not protected.any():
        raise ValueError("no protected head pixels found, check the image, mask and Graphonomy model")

    # Some foreground masks still include a band of clothing touching the neck
    # that CIHP calls background. Separate that band before checking connectivity.
    bottom = np.nonzero(remaining & (labels != 0))[0].max() + 1
    background = remaining & (labels == 0)
    _, ids, stats, centers = cv2.connectedComponentsWithStats(background.astype(np.uint8))
    lower = (stats[:, cv2.CC_STAT_AREA] >= ISLAND_MIN_AREA) & (centers[:, 1] >= bottom - ISLAND_LOWER_MARGIN)
    lower[0] = False
    remaining &= ~lower[ids]

    # Keep protected components even when the silhouette splits at a thin edge.
    _, ids, stats, centers = cv2.connectedComponentsWithStats(remaining.astype(np.uint8))
    keep = (stats[:, cv2.CC_STAT_AREA] >= ISLAND_MIN_AREA) & (centers[:, 1] < bottom - ISLAND_LOWER_MARGIN)
    keep[ids[protected]] = True
    keep[0] = False
    return keep[ids]


def mask_sequence(metadata, rows, output, parse, resume=False):
    source = metadata.parent
    fields = ("file_path", "fg_mask_path", "flame_param_path")
    inputs = sha256(metadata.read_bytes())
    for name in sorted({row[key] for row in rows for key in fields}):
        info = (source / name).stat()
        inputs.update(f"{info.st_size}:{info.st_mtime_ns}\n".encode())
    receipt = {"inputs": inputs.hexdigest(), "recipe": sha256(Path(__file__).read_bytes()).hexdigest(),
               "images": len(rows)}
    marker = "graphonomy.json"
    if output.exists() or output.is_symlink():
        if resume and not output.is_symlink() and (output / marker).is_file():
            if json.loads((output / marker).read_text()) == receipt and all(
                (output / row[key]).is_file() for row in rows for key in fields
            ):
                print(f"Reusing {output.name}", flush=True)
                return
        raise FileExistsError(f"choose a new masked directory or resume a completed sequence: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "sequence"
        stage.mkdir()
        for i, row in enumerate(rows):
            image, mask, flame = (Path(row[k]) for k in fields)
            if image.suffix != ".png" or mask.suffix != ".png" or flame.suffix != ".npz":
                raise ValueError(f"expected PNG images, PNG masks and NPZ motion in {metadata}")
            for path in (image, mask, flame):
                (stage / path.parent).mkdir(parents=True, exist_ok=True)
            if not (stage / flame).exists():
                shutil.copyfile(source / flame, stage / flame)
            with Image.open(source / image) as im, Image.open(source / mask) as alpha:
                rgb = np.array(im.convert("RGB"))
                foreground = np.asarray(alpha.convert("L"))
            try:
                head = head_mask(foreground, parse(rgb))
            except ValueError as error:
                raise ValueError(f"{source / image}: {error}") from error
            rgb[(foreground > FOREGROUND_THRESHOLD) & ~head] = 255
            with (stage / image).open("xb") as file:
                Image.fromarray(rgb).save(file, format="PNG")
            with (stage / mask).open("xb") as file:
                Image.fromarray(head.astype(np.uint8) * 255).save(file, format="PNG")
            if (i + 1) % 64 == 0 or i + 1 == len(rows):
                print(f"{output.name} {i + 1}/{len(rows)}", flush=True)
        (stage / marker).write_text(json.dumps(receipt) + "\n")
        stage.rename(output)


if __name__ == "__main__":
    from prepare_306_union import sequences

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subject", default="306", help="three-digit subject ID (default: 306)")
    p.add_argument("--tracked", type=Path, required=True, help="parent of the ten calibrated sequences")
    p.add_argument("--masked", type=Path, required=True, help="separate output root for the masked sequences")
    p.add_argument("--graphonomy", type=Path, required=True, help="trusted Graphonomy checkout")
    p.add_argument("--weights", type=Path, required=True, help="official CIHP inference.pth")
    p.add_argument("--resume", action="store_true", help="reuse completed sequences from the same unchanged inputs")
    args = p.parse_args()
    try:
        tracked, masked = args.tracked.resolve(), args.masked.resolve()
        if masked == tracked or masked.is_relative_to(tracked):
            p.error("--masked must be outside the tracked directory")
        cv2.setNumThreads(1)
        parser = graphonomy(args.graphonomy.resolve(), args.weights)
        for _, metadata, document, _ in sequences(tracked, args.subject):
            mask_sequence(metadata, document["frames"], masked / metadata.parent.name, parser, args.resume)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        p.exit(1, f"{p.prog}: {error}\n")
