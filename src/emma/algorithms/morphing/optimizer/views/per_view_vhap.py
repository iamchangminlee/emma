"""Qualified per-view VHAP-fit discovery and lookup for RouteCore."""

from __future__ import annotations

import glob
import os
import re


def canonical_mvc_vhap_fit_key(text):
    base = os.path.basename(str(text or ""))
    stem = os.path.splitext(base)[0]
    m = re.match(r"^mv_\d{4}_(.+)$", stem)
    if m:
        stem = os.path.splitext(m.group(1))[0]
    m = re.search(r"(\d{5}_\d{2})", stem)
    if m:
        return m.group(1)
    m = re.search(r"front_(\d+)", stem)
    if m:
        return f"front_{m.group(1)}"
    return stem


def canonical_mvc_find_vhap_fit_mesh(run_dir):
    mesh_dir = os.path.join(run_dir, "train", "mesh")
    preferred = [
        os.path.join(mesh_dir, "frame_00000_2499_rgb_init_offset_refined_v1.obj"),
        os.path.join(mesh_dir, "frame_00000_2499_rgb_init_offset.obj"),
    ]
    for path in preferred:
        if os.path.exists(path):
            return path
    candidates = sorted(glob.glob(os.path.join(mesh_dir, "frame_00000_*rgb_init_offset*.obj")))
    if not candidates:
        candidates = sorted(glob.glob(os.path.join(mesh_dir, "*.obj")))
    if not candidates:
        return ""
    refined = [p for p in candidates if "refined" in os.path.basename(p)]
    return refined[-1] if refined else candidates[-1]


def canonical_mvc_collect_per_view_vhap_fits(root):
    root = str(root or "")
    if not root or not os.path.isdir(root):
        return {}
    mapping = {}
    for seq_dir in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(seq_dir):
            continue
        key = canonical_mvc_vhap_fit_key(os.path.basename(seq_dir))
        run_dirs = [d for d in sorted(glob.glob(os.path.join(seq_dir, "*")), reverse=True) if os.path.isdir(d)]
        for run_dir in run_dirs:
            npz_path = os.path.join(run_dir, "tracked_flame_params_30.npz")
            obj_path = canonical_mvc_find_vhap_fit_mesh(run_dir)
            if os.path.exists(npz_path) and obj_path and os.path.exists(obj_path):
                mapping[key] = {
                    "npz": npz_path,
                    "obj": obj_path,
                    "run": run_dir,
                }
                break
    return mapping


def canonical_mvc_lookup_per_view_vhap_fit(mapping, name):
    if not mapping:
        return None
    key = canonical_mvc_vhap_fit_key(name)
    if key in mapping:
        return mapping[key]
    base = os.path.basename(str(name or ""))
    stem = os.path.splitext(base)[0]
    for candidate in (base, stem):
        if candidate in mapping:
            return mapping[candidate]
    return None


__all__ = [
    "canonical_mvc_vhap_fit_key",
    "canonical_mvc_find_vhap_fit_mesh",
    "canonical_mvc_collect_per_view_vhap_fits",
    "canonical_mvc_lookup_per_view_vhap_fit",
]
