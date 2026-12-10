"""Build optimizer responsibility controls from the frozen route maps.

This is a direct, typed port of the approved route-control calculation.  Array
operation order, NumPy dtypes and serialization order are intentionally kept
stable so reproduced ``.npy`` outputs remain byte-exact.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


class RouteControlsError(RuntimeError):
    """Raised when route-control inputs violate the frozen contract."""


@dataclass(frozen=True)
class RouteControlParameters:
    normal_axis: int = 1
    tangent_cap: float = 0.16
    src_block_floor: float = 0.15
    src_pres_geo_block: float = 0.98
    src_pres_app_block: float = 0.98
    src_pres_opacity_block: float = 0.98
    uncertain_suppression: float = 0.35
    hair2skin_geo_boost: float = 1.0
    hair2skin_app_boost: float = 1.0
    hair2skin_transport_boost: float = 1.0
    hair2skin_volume_boundary_weight: float = 0.0
    hair2skin_volume_spill_weight: float = 0.0
    hair2skin_geo_volume_weight: float = 0.0
    hair2skin_app_volume_weight: float = 0.0
    hair2skin_physical_volume_weight: float = 1.0
    hair2skin_transport_volume_weight: float = 1.0
    geo_opacity_release: float = 1.0
    app_opacity_release: float = 0.0
    app_opacity_release_geo_ceiling: float = 0.30
    opacity_release_surf_suppression: float = 1.0
    hair2skin_surf_suppression: float = 1.0


def _load_mask(route_dir: Path, name: str, count: int) -> np.ndarray:
    path = route_dir / name
    if not path.exists():
        return np.full((count,), 0.0, dtype=np.float32)
    value = np.load(path).astype(np.float32).reshape(-1)
    output = np.full((count,), 0.0, dtype=np.float32)
    copied = min(count, value.shape[0])
    output[:copied] = value[:copied]
    return np.clip(output, 0.0, 1.0)


def _source_checkpoint_xyz(checkpoint: Path) -> np.ndarray:
    # The detached checkpoint is a trusted, SHA-bound scientific input.  The
    # legacy process set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1; spell that contract
    # out here so PyTorch 2.6's changed default cannot alter behavior.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (
        isinstance(payload, (tuple, list))
        and payload
        and isinstance(payload[0], (tuple, list))
    ):
        model = payload[0]
        if len(model) > 1 and torch.is_tensor(model[1]):
            return model[1].detach().cpu().numpy().astype(np.float32)
    if isinstance(payload, dict):
        for key in ("_xyz", "xyz", "gaussians._xyz"):
            value = payload.get(key)
            if torch.is_tensor(value):
                return value.detach().cpu().numpy().astype(np.float32)
    raise RouteControlsError(
        f"cannot locate source Gaussian local xyz in checkpoint: {checkpoint}"
    )


def _stats(value: np.ndarray) -> dict[str, float | int]:
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    return {
        "n": int(array.size),
        "min": float(array.min()) if array.size else 0.0,
        "mean": float(array.mean()) if array.size else 0.0,
        "max": float(array.max()) if array.size else 0.0,
        "gt_0_1": int((array > 0.1).sum()),
        "gt_0_5": int((array > 0.5).sum()),
    }


def build_route_controls(
    *,
    route_dir: Path,
    source_checkpoint: Path,
    output_dir: Path,
    parameters: RouteControlParameters = RouteControlParameters(),
) -> dict[str, Any]:
    """Execute the frozen route-control calculation into a fresh directory."""

    route_dir = route_dir.resolve()
    source_checkpoint = source_checkpoint.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    xyz = _source_checkpoint_xyz(source_checkpoint)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise RouteControlsError(f"expected source xyz [N,3], got {xyz.shape}")
    count = int(xyz.shape[0])

    target_geo = _load_mask(route_dir, "gaussian_tgt_geo.npy", count)
    target_app = _load_mask(route_dir, "gaussian_tgt_app.npy", count)
    source_preserve = _load_mask(route_dir, "gaussian_src_pres.npy", count)
    surface_cover = _load_mask(route_dir, "gaussian_surf_cover.npy", count)
    hair2skin = _load_mask(route_dir, "gaussian_hair2skin.npy", count)
    hair_boundary = _load_mask(
        route_dir, "gaussian_hair_boundary_weak.npy", count
    )
    hair_spill = _load_mask(route_dir, "gaussian_hair_spill_weak.npy", count)
    uncertain = _load_mask(route_dir, "gaussian_uncertain_region.npy", count)

    p = parameters
    hair2skin_volume = np.maximum(
        hair2skin,
        np.maximum(
            p.hair2skin_volume_boundary_weight * hair_boundary,
            p.hair2skin_volume_spill_weight * hair_spill,
        ),
    )
    hair2skin_volume = np.clip(hair2skin_volume, 0.0, 1.0)
    hair2skin_geo = np.maximum(
        hair2skin, p.hair2skin_geo_volume_weight * hair2skin_volume
    )
    hair2skin_app = np.maximum(
        hair2skin, p.hair2skin_app_volume_weight * hair2skin_volume
    )
    hair2skin_physical = np.maximum(
        hair2skin, p.hair2skin_physical_volume_weight * hair2skin_volume
    )
    hair2skin_transport = np.maximum(
        hair2skin, p.hair2skin_transport_volume_weight * hair2skin_volume
    )

    source_block = np.clip(
        (source_preserve - p.src_block_floor)
        / max(1.0 - p.src_block_floor, 1e-8),
        0.0,
        1.0,
    )
    uncertain_block = p.uncertain_suppression * uncertain

    geo_edit = np.maximum(target_geo, p.hair2skin_geo_boost * hair2skin_geo)
    geo_edit = (
        geo_edit
        * (1.0 - p.src_pres_geo_block * source_block)
        * (1.0 - uncertain_block)
    )
    geo_edit = np.clip(geo_edit, 0.0, 1.0)

    app_edit = np.maximum(target_app, p.hair2skin_app_boost * hair2skin_app)
    app_edit = (
        app_edit
        * (1.0 - p.src_pres_app_block * source_block)
        * (1.0 - uncertain_block)
    )
    app_edit = np.clip(app_edit, 0.0, 1.0)

    if p.app_opacity_release > 0.0:
        geo_ceiling = max(float(p.app_opacity_release_geo_ceiling), 1e-8)
        low_geo_gate = np.clip(
            (geo_ceiling - target_geo) / geo_ceiling, 0.0, 1.0
        )
        app_opacity_release = (
            p.app_opacity_release * target_app * low_geo_gate
        )
    else:
        app_opacity_release = np.zeros_like(target_app)
    opacity_edit = np.clip(
        np.maximum(
            np.maximum(
                hair2skin_physical, p.geo_opacity_release * target_geo
            ),
            app_opacity_release,
        ),
        0.0,
        1.0,
    )
    opacity_edit = opacity_edit * (
        1.0 - p.src_pres_opacity_block * source_block
    )
    opacity_edit = np.clip(opacity_edit, 0.0, 1.0)

    source_alpha_preserve = surface_cover * (
        1.0 - p.opacity_release_surf_suppression * opacity_edit
    )
    source_alpha_preserve = source_alpha_preserve * (
        1.0 - p.hair2skin_surf_suppression * hair2skin_physical
    )
    source_alpha_preserve = np.clip(source_alpha_preserve, 0.0, 1.0)

    transport_mask = np.maximum(
        target_geo, p.hair2skin_transport_boost * hair2skin_transport
    )
    transport_mask = (
        transport_mask
        * (1.0 - p.src_pres_geo_block * source_block)
        * (1.0 - uncertain_block)
    )
    transport_mask = np.clip(transport_mask, 0.0, 1.0)

    target = xyz.copy()
    normal_axis = max(0, min(2, int(p.normal_axis)))
    tangent_axes = [axis for axis in range(3) if axis != normal_axis]
    target[:, normal_axis] = 0.0
    tangent = target[:, tangent_axes]
    tangent_norm = np.linalg.norm(tangent, axis=1)
    over = tangent_norm > max(p.tangent_cap, 1e-8)
    if np.any(over):
        tangent[over] *= (
            p.tangent_cap / np.maximum(tangent_norm[over], 1e-8)
        )[:, None]
        target[:, tangent_axes] = tangent

    files = {
        "source_anchor_geo_edit": output_dir
        / "gaussian_source_anchor_geo_edit.npy",
        "source_anchor_app_edit": output_dir
        / "gaussian_source_anchor_app_edit.npy",
        "source_anchor_opacity_edit": output_dir
        / "gaussian_source_anchor_opacity_edit.npy",
        "source_alpha_preserve": output_dir
        / "gaussian_source_alpha_preserve.npy",
        "splat_transport_mask": output_dir / "gaussian_splat_transport_mask.npy",
        "splat_transport_target": output_dir
        / "gaussian_splat_transport_target_local.npy",
        "hair2skin_volume": output_dir / "gaussian_hair2skin_volume.npy",
    }
    arrays = {
        "source_anchor_geo_edit": geo_edit,
        "source_anchor_app_edit": app_edit,
        "source_anchor_opacity_edit": opacity_edit,
        "source_alpha_preserve": source_alpha_preserve,
        "splat_transport_mask": transport_mask,
        "splat_transport_target": target,
        "hair2skin_volume": hair2skin_volume,
    }
    for name, value in arrays.items():
        np.save(files[name], value.astype(np.float32))

    summary: dict[str, Any] = {
        "route_dir": str(route_dir),
        "source_checkpoint": str(source_checkpoint),
        "source_count": count,
        "normal_axis": normal_axis,
        "tangent_cap": float(p.tangent_cap),
        "maps": {
            "source_anchor_geo_edit": _stats(geo_edit),
            "source_anchor_app_edit": _stats(app_edit),
            "source_anchor_opacity_edit": _stats(opacity_edit),
            "source_alpha_preserve": _stats(source_alpha_preserve),
            "splat_transport_mask": _stats(transport_mask),
            "src_pres": _stats(source_preserve),
            "surf_cover": _stats(surface_cover),
            "hair2skin": _stats(hair2skin),
            "app_opacity_release": _stats(app_opacity_release),
            "hair_boundary_weak": _stats(hair_boundary),
            "hair_spill_weak": _stats(hair_spill),
            "hair2skin_volume": _stats(hair2skin_volume),
        },
        "files": {name: str(path) for name, path in files.items()},
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (output_dir / "outputs.env").write_text(
        "\n".join(
            [
                f"EMS4D_OPT_SOURCE_COUNT={count}",
                f"EMS4D_OPT_SOURCE_ANCHOR_GEO_EDIT={files['source_anchor_geo_edit']}",
                f"EMS4D_OPT_SOURCE_ANCHOR_APP_EDIT={files['source_anchor_app_edit']}",
                "EMS4D_OPT_SOURCE_ANCHOR_OPACITY_EDIT="
                f"{files['source_anchor_opacity_edit']}",
                f"EMS4D_OPT_SOURCE_ALPHA_PRESERVE={files['source_alpha_preserve']}",
                f"EMS4D_OPT_SPLAT_TRANSPORT_MASK={files['splat_transport_mask']}",
                "EMS4D_OPT_SPLAT_TRANSPORT_TARGET="
                f"{files['splat_transport_target']}",
                f"EMS4D_OPT_HAIR2SKIN_VOLUME={files['hair2skin_volume']}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return summary


__all__ = [
    "RouteControlParameters",
    "RouteControlsError",
    "build_route_controls",
]
