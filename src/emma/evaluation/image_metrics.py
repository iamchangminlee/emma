"""Compute the frozen CLIP-S, CLIP-C, and StyleID paper metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from emma.evaluation.protocol import EvaluationCase, load_evaluation_case
from emma.optimization.paper_recipe import FULL_RECIPE_ID
from emma.evaluation.render import artifact, verify_render_manifest
from emma.runtime.profile import fingerprint


STYLE_DISPLAY = {"yoda": "Yoda", "megamind": "Megamind", "gru": "Gru"}


class ImageMetricError(RuntimeError):
    """Raised when image pairing, model loading, or metric publication fails."""


def verify_image_metric_contract(
    path: Path, expected_scopes: tuple[str, ...] = ("neutral", "animation")
) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise ImageMetricError(f"missing or unsafe image metric contract: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    claimed = document.pop("manifest_payload_sha256", None)
    if claimed != fingerprint(document):
        raise ImageMetricError(f"image metric contract fingerprint mismatch: {path}")
    if document.get("metrics") != ["clip_s", "clip_c", "styleid"]:
        raise ImageMetricError("image metric inventory changed")
    scopes = document.get("scopes")
    if (
        not isinstance(scopes, dict)
        or len(scopes) != len(expected_scopes)
        or set(scopes) != set(expected_scopes)
    ):
        raise ImageMetricError("image metric scope inventory changed")
    for scope in expected_scopes:
        scope_record = scopes[scope]
        for name in ("metrics", "table"):
            current = artifact(Path(scope_record[name]["path"]))
            if current != scope_record[name]:
                raise ImageMetricError(f"metric artifact changed: {current['path']}")
    document["manifest_payload_sha256"] = claimed
    return document


def _records(case: EvaluationCase) -> dict[str, dict[str, Any]]:
    return {
        str(record["logical_path"]): record for record in case.optimization.plan.records
    }


def _paired_paths(case: EvaluationCase, scope: str) -> tuple[list[Path], list[Path], list[tuple[str, int]]]:
    source = verify_render_manifest(
        case.optimization.plan.evaluation_root
        / "source_reference"
        / scope
        / "render_manifest.json"
    )
    edited = verify_render_manifest(case.output_root / scope / "render_manifest.json")
    expected_cameras = (
        [record.name for record in case.neutral_cameras]
        if scope == "neutral"
        else [record.name for record in case.animation_cameras]
    )
    for label, payload in (("source", source), ("edited", edited)):
        if payload["scope"] != scope or payload["camera_names"] != expected_cameras:
            raise ImageMetricError(f"{label} {scope} render contract mismatch")
        if not payload.get("official_full_sequence"):
            raise ImageMetricError(f"{label} {scope} render is not an official full sequence")
    source_keys = [(row["camera_name"], int(row["timestep"])) for row in source["renders"]]
    edited_keys = [(row["camera_name"], int(row["timestep"])) for row in edited["renders"]]
    if source_keys != edited_keys:
        raise ImageMetricError(f"source/edited {scope} camera-timestep inventory mismatch")
    return (
        [Path(row["artifact"]["path"]) for row in source["renders"]],
        [Path(row["artifact"]["path"]) for row in edited["renders"]],
        source_keys,
    )


def _chunks(values: list[Path], size: int) -> Iterable[list[Path]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _read_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def _normalize(features: Any) -> Any:
    return features / features.norm(dim=-1, keepdim=True).clamp_min(1.0e-12)


def _encode_images(
    paths: list[Path], clip_model: Any, style_model: Any, style_processor: Any, device: Any, batch_size: int
) -> tuple[Any, Any]:
    import torch
    import torch.nn.functional as functional
    import torchvision.transforms.functional as transforms

    mean = torch.tensor((0.48145466, 0.4578275, 0.40821073), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.26862954, 0.26130258, 0.27577711), device=device).view(1, 3, 1, 1)
    clip_outputs = []
    style_outputs = []
    with torch.no_grad():
        for batch_paths in _chunks(paths, batch_size):
            images = [_read_rgb(path) for path in batch_paths]
            pixels = torch.stack([transforms.to_tensor(image) for image in images]).to(device)
            pixels = functional.interpolate(
                pixels.float(), size=224, mode="bicubic", align_corners=False
            )
            clip_outputs.append(
                _normalize(clip_model.get_image_features(pixel_values=(pixels - mean) / std)).cpu()
            )
            style_inputs = style_processor(images=images, return_tensors="pt").to(device)
            style_outputs.append(_normalize(style_model.get_image_features(**style_inputs)).cpu())
    return torch.cat(clip_outputs), torch.cat(style_outputs)


def _encode_text(text: str, model: Any, tokenizer: Any, device: Any) -> Any:
    import torch

    with torch.no_grad():
        tokens = tokenizer([text], padding=True, truncation=True, return_tensors="pt").to(device)
        return _normalize(model.get_text_features(**tokens)).cpu()


def _summary(values: np.ndarray) -> dict[str, float | int]:
    finite = np.asarray(values[np.isfinite(values)], dtype=np.float64)
    if finite.size != values.size or finite.size == 0:
        raise ImageMetricError("metric contains non-finite values")
    return {
        "count": int(finite.size),
        "mean": float(finite.mean()),
        "std": float(finite.std()),
        "min": float(finite.min()),
        "max": float(finite.max()),
    }


def _write_json_no_replace(path: Path, document: dict[str, Any]) -> None:
    payload = dict(document)
    payload["manifest_payload_sha256"] = fingerprint(payload)
    encoded = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8")
    descriptor = os.open(
        path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0), 0o444
    )
    try:
        view = memoryview(encoded)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise ImageMetricError(f"short metric manifest write: {path}")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def compute_image_metrics(
    *,
    case_key: str,
    run_id: str,
    device_name: str = "cuda",
    batch_size: int = 16,
    recipe_id: str = FULL_RECIPE_ID,
    scopes: tuple[str, ...] = ("neutral", "animation"),
) -> Path:
    import torch
    import torch.nn.functional as functional
    from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer

    if batch_size <= 0:
        raise ImageMetricError("batch_size must be positive")
    if not scopes or any(scope not in {"neutral", "animation"} for scope in scopes):
        raise ImageMetricError("scopes must contain neutral and/or animation")
    if len(set(scopes)) != len(scopes):
        raise ImageMetricError("metric scopes must be unique")
    case = load_evaluation_case(
        case_key=case_key, run_id=run_id, recipe_id=recipe_id
    )
    output = case.optimization.plan.evaluation_root / "metrics" / "image"
    contract_path = output / "evaluation_contract.json"
    if contract_path.exists():
        raise ImageMetricError(f"image metrics already exist: {contract_path}")
    output.mkdir(parents=True, exist_ok=True)
    records = _records(case)
    clip_record = records["models/metrics/openai_clip_vit_l_14"]
    style_record = records["models/metrics/kwanY_styleid"]
    clip_root = Path(str(clip_record["path"]))
    style_cache = Path(str(style_record["path"]))
    revision = (style_cache / "refs" / "main").read_text(encoding="utf-8").strip()
    style_root = style_cache / "snapshots" / revision
    device = torch.device(device_name)
    clip_model = CLIPModel.from_pretrained(str(clip_root), local_files_only=True).to(device)
    tokenizer = CLIPTokenizer.from_pretrained(str(clip_root), local_files_only=True)
    style_model = CLIPModel.from_pretrained(str(style_root), local_files_only=True).to(device)
    style_processor = CLIPProcessor.from_pretrained(str(style_root), local_files_only=True)
    clip_model.eval().requires_grad_(False)
    style_model.eval().requires_grad_(False)

    source_prompt = str(case.protocol["metric_contract"]["source_prompt"])
    display_style = STYLE_DISPLAY.get(case.optimization.plan.case.style_slug, case.optimization.plan.case.style)
    target_prompt = str(case.protocol["metric_contract"]["target_prompt_template"]).format(
        style=display_style
    )
    source_text = _encode_text(source_prompt, clip_model, tokenizer, device)
    target_text = _encode_text(target_prompt, clip_model, tokenizer, device)
    scope_contracts: dict[str, Any] = {}
    for scope in scopes:
        source_paths, edited_paths, keys = _paired_paths(case, scope)
        print(f"[EMMA-METRIC] scope={scope} source_images={len(source_paths)}", flush=True)
        source_clip, source_style = _encode_images(
            source_paths, clip_model, style_model, style_processor, device, batch_size
        )
        print(f"[EMMA-METRIC] scope={scope} edited_images={len(edited_paths)}", flush=True)
        edited_clip, edited_style = _encode_images(
            edited_paths, clip_model, style_model, style_processor, device, batch_size
        )
        clip_s = functional.cosine_similarity(edited_clip, target_text).numpy()
        clip_c = functional.cosine_similarity(
            edited_clip - source_clip, target_text - source_text
        ).numpy()
        styleid = functional.cosine_similarity(source_style, edited_style).numpy()
        rows = [
            {
                "view_index": index,
                "camera_name": camera,
                "timestep": timestep,
                "source_image": str(source_paths[index]),
                "edited_image": str(edited_paths[index]),
                "clip_s": float(clip_s[index]),
                "clip_c": float(clip_c[index]),
                "styleid": float(styleid[index]),
            }
            for index, (camera, timestep) in enumerate(keys)
        ]
        result = {
            "schema_version": 1,
            "kind": "emms.paper-image-metrics",
            "scope": scope,
            "identity": case.optimization.plan.case.identity,
            "style": case.optimization.plan.case.style,
            "variant": case.optimization.plan.case.variant,
            "source_prompt": source_prompt,
            "target_prompt": target_prompt,
            "summary": {
                "clip_s": _summary(clip_s),
                "clip_c": _summary(clip_c),
                "styleid": _summary(styleid),
            },
            "per_view": rows,
            "forbidden_metrics_computed": [],
        }
        scope_dir = output / scope
        scope_dir.mkdir()
        json_path = scope_dir / "metrics.json"
        _write_json_no_replace(json_path, result)
        csv_path = scope_dir / "metrics.csv"
        with csv_path.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        scope_contracts[scope] = {
            "render_count": len(rows),
            "metrics": artifact(json_path),
            "table": artifact(csv_path),
            "summary": result["summary"],
        }
        print(
            f"[EMMA-METRIC] scope={scope} CLIP-S={result['summary']['clip_s']['mean']:.6f} "
            f"CLIP-C={result['summary']['clip_c']['mean']:.6f} "
            f"StyleID={result['summary']['styleid']['mean']:.6f}",
            flush=True,
        )
    _write_json_no_replace(
        contract_path,
        {
            "schema_version": 1,
            "kind": "emms.paper-image-metric-contract",
            "protocol": artifact(case.protocol_path),
            "identity": case.optimization.plan.case.identity,
            "style": case.optimization.plan.case.style,
            "variant": case.optimization.plan.case.variant,
            "source_prompt": source_prompt,
            "target_prompt": target_prompt,
            "models": {
                "clip": {
                    "path": str(clip_root),
                    "detached_tree_sha256": clip_record["sha256"],
                },
                "styleid": {
                    "path": str(style_root),
                    "detached_tree_sha256": style_record["sha256"],
                    "revision": revision,
                },
            },
            "scopes": scope_contracts,
            "metrics": ["clip_s", "clip_c", "styleid"],
            "forbidden_metrics": case.protocol["metric_contract"]["forbidden_metrics"],
            "offline_models_only": True,
            "network_fallback": False,
            "legacy_paths_opened": 0,
        },
    )
    return contract_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, dest="case_key")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--recipe-id", default=FULL_RECIPE_ID)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--scope", choices=("both", "neutral", "animation"), default="both"
    )
    args = parser.parse_args()
    scopes = ("neutral", "animation") if args.scope == "both" else (args.scope,)
    path = compute_image_metrics(
        case_key=args.case_key,
        run_id=args.run_id,
        device_name=args.device,
        batch_size=args.batch_size,
        recipe_id=args.recipe_id,
        scopes=scopes,
    )
    print(f"[EMMA-IMAGE-METRICS-OK] contract={path}")


if __name__ == "__main__":
    main()


__all__ = ["ImageMetricError", "compute_image_metrics", "verify_image_metric_contract"]
