"""Resolve and authenticate the offline models used before map construction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from emma.paths import (
    EMMA_RESOURCE_ROOT,
    EMMS_SOURCE_ROOT,
    EMMS_STAGING_ROOT,
    captured_path,
)
from emma.runtime.integrity import fingerprint
from emma.runtime.integrity import sha256_file as _sha256

LOCK_PATH = EMMS_SOURCE_ROOT / "environment" / "target-preprocess-assets-v1.json"
ASSET_ROOT = EMMS_STAGING_ROOT / "assets"


class PreprocessAssetError(RuntimeError):
    """Raised when an offline target-preprocess dependency changed or is absent."""


@dataclass(frozen=True)
class PreprocessAssets:
    root: Path
    tree_sha256: str
    dsine_root: Path
    dsine_checkpoint: Path
    dsine_config: Path
    dsine_encoder_checkpoint: Path
    depth_model: Path
    star_root: Path
    star_predictor: Path
    star_model: Path
    u2net_model: Path
    geffnet_root: Path
    vhap_nvdiffrast_root: Path
    vhap_runtime: Path
    flux2_model: Path
    vhap_flame: Path
    uv_masks: Path


def _load_lock() -> dict[str, Any]:
    if not LOCK_PATH.is_file() or LOCK_PATH.is_symlink():
        raise PreprocessAssetError(f"missing preprocess asset lock: {LOCK_PATH}")
    document = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    claimed = document.pop("lock_payload_sha256", None)
    if claimed != fingerprint(document):
        raise PreprocessAssetError("preprocess asset lock digest mismatch")
    document["lock_payload_sha256"] = claimed
    if (
        document.get("schema_version") != 1
        or document.get("kind") != "emms.target-preprocess-asset-lock"
        or document.get("status") != "captured-offline"
        or document.get("network_fallback") is not False
    ):
        raise PreprocessAssetError("unexpected preprocess asset lock contract")
    return document


def _require_file(path: Path, digest: str, label: str) -> Path:
    if not path.is_file() or path.is_symlink() or _sha256(path) != digest:
        raise PreprocessAssetError(f"{label} identity mismatch: {path}")
    return path


def _load_shared_capture_receipt(lock: dict[str, Any]) -> dict[str, Any]:
    record = lock.get("shared_asset_capture_receipt")
    if not isinstance(record, dict):
        raise PreprocessAssetError("shared asset capture receipt is not locked")
    path = captured_path(record["path"])
    try:
        path.relative_to(EMMA_RESOURCE_ROOT)
    except ValueError as error:
        raise PreprocessAssetError(f"shared asset receipt escapes EMMS: {path}") from error
    _require_file(path, str(record.get("sha256", "")), "shared asset receipt")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PreprocessAssetError(f"invalid shared asset receipt: {path}") from error
    claimed = document.pop("receipt_sha256", None)
    if (
        claimed != record.get("receipt_payload_sha256")
        or claimed != fingerprint(document)
        or document.get("kind") != "emms.scientific-asset-capture-receipt"
        or document.get("status") != "captured-partial-closure"
        or document.get("network_access") != 0
        or document.get("legacy_writes") != 0
    ):
        raise PreprocessAssetError("shared asset capture receipt mismatch")
    document["receipt_sha256"] = claimed
    return document


def _verify_shared_component(
    root: Path,
    *,
    receipt: dict[str, Any],
    prefix: str,
    expected_tree_sha256: str,
) -> None:
    components = receipt.get("components")
    component = next(
        (
            item
            for item in components
            if isinstance(item, dict) and item.get("destination_prefix") == prefix
        ),
        None,
    ) if isinstance(components, list) else None
    tree = receipt.get("tree")
    records = tree.get("records") if isinstance(tree, dict) else None
    if not isinstance(component, dict) or not isinstance(records, list):
        raise PreprocessAssetError(f"shared asset inventory is missing: {prefix}")
    selected = [
        item
        for item in records
        if isinstance(item, dict)
        and (item.get("path") == prefix or str(item.get("path", "")).startswith(f"{prefix}/"))
    ]
    regular = [item for item in selected if item.get("type") == "regular"]
    if (
        fingerprint(selected) != expected_tree_sha256
        or component.get("tree_sha256") != expected_tree_sha256
        or component.get("regular_files") != len(regular)
        or component.get("regular_bytes")
        != sum(int(item["size_bytes"]) for item in regular)
    ):
        raise PreprocessAssetError(f"shared asset component receipt mismatch: {prefix}")

    expected = {
        str(item["path"])[len(prefix) + 1 :]: item
        for item in regular
    }
    observed: dict[str, Path] = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise PreprocessAssetError(f"shared asset contains a symlink: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise PreprocessAssetError(f"unsupported shared asset entry: {path}")
        observed[path.relative_to(root).as_posix()] = path
    if set(observed) != set(expected):
        raise PreprocessAssetError(f"shared asset membership changed: {root}")
    for relative, path in observed.items():
        record = expected[relative]
        if path.stat().st_size != record.get("size_bytes"):
            raise PreprocessAssetError(f"shared asset size changed: {path}")


def verify_preprocess_assets() -> PreprocessAssets:
    """Verify the required model files and locked asset inventory."""

    lock = _load_lock()
    root = ASSET_ROOT / str(lock["asset_directory"])
    if not root.is_dir() or root.is_symlink():
        raise PreprocessAssetError(f"missing preprocess asset tree: {root}")
    if not root.name.endswith(str(lock["tree_sha256"])[:20]):
        raise PreprocessAssetError("preprocess asset directory is not content-addressed")
    components = lock["components"]
    dsine = root / "models" / "dsine"
    depth = root / "models" / "depth-anything-v2-small"
    star = root / "models" / "star"
    u2net = root / "models" / "u2net" / "u2net.onnx"
    shared = lock["shared_assets"]
    runtimes = lock["preprocess_runtimes"]
    flux = ASSET_ROOT / shared["flux2_root"]
    flame = ASSET_ROOT / shared["vhap_flame_root"]
    vhap_runtime = EMMS_STAGING_ROOT / "dependencies" / runtimes["vhap_directory"]
    geffnet_root = EMMS_STAGING_ROOT / "dependencies" / runtimes["geffnet_directory"]
    vhap_nvdiffrast_root = (
        EMMS_STAGING_ROOT
        / "dependencies"
        / runtimes["vhap_nvdiffrast_directory"]
    )

    dsine_checkpoint = _require_file(
        dsine / "checkpoints" / "exp001_cvpr2024" / "dsine.pt",
        components["dsine"]["checkpoint_sha256"],
        "DSINE checkpoint",
    )
    dsine_config = _require_file(
        dsine / "experiments" / "exp001_cvpr2024" / "dsine.txt",
        components["dsine"]["config_sha256"],
        "DSINE config",
    )
    dsine_encoder_checkpoint = _require_file(
        dsine
        / "torch"
        / "hub"
        / "checkpoints"
        / "tf_efficientnet_b5_ap-9e82fae8.pth",
        components["dsine"]["encoder_checkpoint_sha256"],
        "DSINE EfficientNet-B5 encoder checkpoint",
    )
    _require_file(
        depth / "model.safetensors",
        components["depth_anything_v2_small"]["model_sha256"],
        "Depth Anything checkpoint",
    )
    star_predictor = _require_file(
        star / "weights" / "shape_predictor_68_face_landmarks.dat",
        components["star"]["predictor_sha256"],
        "STAR dlib predictor",
    )
    star_model = _require_file(
        star / "weights" / "300W_STARLoss_NME_2_87.pkl",
        components["star"]["model_sha256"],
        "STAR landmark model",
    )
    _require_file(u2net, components["u2net"]["model_sha256"], "U2Net model")
    if not flux.is_dir() or flux.is_symlink():
        raise PreprocessAssetError(f"missing FLUX2 model: {flux}")
    if not flame.is_dir() or flame.is_symlink():
        raise PreprocessAssetError(f"missing VHAP FLAME assets: {flame}")
    shared_receipt = _load_shared_capture_receipt(lock)
    if captured_path(shared_receipt["destination"]) != flux.parents[2]:
        raise PreprocessAssetError("shared asset destination binding mismatch")
    _verify_shared_component(
        flux,
        receipt=shared_receipt,
        prefix=shared["flux2_root"].split("/", 1)[1],
        expected_tree_sha256=shared["flux2_tree_sha256"],
    )
    _verify_shared_component(
        flame,
        receipt=shared_receipt,
        prefix=shared["vhap_flame_root"].split("/", 1)[1],
        expected_tree_sha256=shared["vhap_flame_tree_sha256"],
    )
    if not vhap_runtime.is_dir() or vhap_runtime.is_symlink():
        raise PreprocessAssetError(f"missing VHAP preprocess runtime: {vhap_runtime}")
    if not geffnet_root.is_dir() or geffnet_root.is_symlink():
        raise PreprocessAssetError(f"missing geffnet runtime: {geffnet_root}")
    if not vhap_nvdiffrast_root.is_dir() or vhap_nvdiffrast_root.is_symlink():
        raise PreprocessAssetError(
            f"missing VHAP nvdiffrast runtime: {vhap_nvdiffrast_root}"
        )
    if not (vhap_runtime / "asset" / "flame" / "flame2023.pkl").is_file():
        raise PreprocessAssetError("VHAP preprocess runtime has no FLAME assets")
    uv_masks = _require_file(
        flame / "uv_masks.npz", shared["uv_masks_sha256"], "VHAP UV masks"
    )
    return PreprocessAssets(
        root=root,
        tree_sha256=str(lock["tree_sha256"]),
        dsine_root=dsine / "root",
        dsine_checkpoint=dsine_checkpoint,
        dsine_config=dsine_config,
        dsine_encoder_checkpoint=dsine_encoder_checkpoint,
        depth_model=depth,
        star_root=star / "root",
        star_predictor=star_predictor,
        star_model=star_model,
        u2net_model=u2net,
        geffnet_root=geffnet_root,
        vhap_nvdiffrast_root=vhap_nvdiffrast_root,
        vhap_runtime=vhap_runtime,
        flux2_model=flux,
        vhap_flame=flame,
        uv_masks=uv_masks,
    )


__all__ = [
    "PreprocessAssetError",
    "PreprocessAssets",
    "verify_preprocess_assets",
]
