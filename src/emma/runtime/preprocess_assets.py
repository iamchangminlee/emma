"""Resolve and authenticate the offline models used before map construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from emma.paths import EMMS_SOURCE_ROOT, EMMS_STAGING_ROOT
from emma.runtime.integrity import sha256_file, verified_document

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
    uv_masks: Path


def _load_lock() -> dict[str, Any]:
    document = verified_document(LOCK_PATH, "lock_payload_sha256")
    if (
        document.get("schema_version") != 1
        or document.get("kind") != "emms.target-preprocess-asset-lock"
        or document.get("status") != "captured-offline"
        or document.get("network_fallback") is not False
    ):
        raise PreprocessAssetError("unexpected preprocess asset lock contract")
    return document


def _require_file(path: Path, digest: str, label: str) -> Path:
    if not path.is_file() or path.is_symlink() or sha256_file(path) != digest:
        raise PreprocessAssetError(f"{label} identity mismatch: {path}")
    return path


def _verify_model_files(root: Path, expected: dict[str, int]) -> None:
    """Installation hashes every file. Check names and sizes here before loading large weights."""
    observed = {}
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise PreprocessAssetError(f"unsafe shared asset entry: {path}")
        if path.is_file():
            observed[path.relative_to(root).as_posix()] = path.stat().st_size
    if observed != expected:
        raise PreprocessAssetError(f"shared asset inventory or file sizes changed: {root}")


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
    if not all(folder.resolve().is_relative_to(ASSET_ROOT) for folder in (flux, flame)):
        raise PreprocessAssetError("shared model directory escapes the installation")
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
    _require_file(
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
    for directory in (flux, flame, vhap_runtime, geffnet_root, vhap_nvdiffrast_root):
        if not directory.is_dir() or directory.resolve() != directory:
            raise PreprocessAssetError(f"missing or redirected preprocessing directory: {directory}")
    _verify_model_files(flux, shared["flux2_files"])
    _verify_model_files(flame, shared["vhap_flame_files"])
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
        uv_masks=uv_masks,
    )


__all__ = [
    "PreprocessAssetError",
    "PreprocessAssets",
    "verify_preprocess_assets",
]
