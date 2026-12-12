"""Build the UV masks and checker material for completing the side views."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from emma.preprocessing.context import TargetPreprocessContext


SURFACE_KEYS = ("skin", "scalp", "neck", "ears", "eyeballs", "teeth")


def remove_small_components(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    labels, component_count = ndimage.label(mask)
    if component_count == 0:
        return mask.astype(bool)
    sizes = np.bincount(labels.reshape(-1))
    keep_ids = np.flatnonzero(sizes >= int(min_pixels))
    keep_ids = keep_ids[keep_ids != 0]
    return np.isin(labels, keep_ids)


def clean_front_region(raw, surface, recipe):
    """Connect visible texels while retaining enclosed eye and mouth regions."""
    clipped = raw & surface
    seed = remove_small_components(clipped, recipe.clean_min_component_pixels)
    closed = ndimage.binary_closing(seed, iterations=recipe.clean_closing_iterations)
    filled = ndimage.binary_fill_holes(closed)
    opened = ndimage.binary_opening(filled, iterations=recipe.clean_opening_iterations)
    opened = remove_small_components(opened, recipe.clean_min_component_pixels)
    smoothed = ndimage.gaussian_filter(opened.astype(np.float32), sigma=recipe.clean_smooth_sigma)
    clean = smoothed >= recipe.clean_smooth_threshold
    clean = ndimage.binary_fill_holes(clean)
    clean = remove_small_components(clean, recipe.clean_min_component_pixels)

    # Keep the hard protect region inside the semantic head surface, but permit
    # filled eye/mouth holes that are enclosed by the main front component.
    filled_only = clean & (~surface)
    enclosed = filled_only & ndimage.binary_fill_holes(surface)
    clean = (clean & surface) | enclosed
    clean = remove_small_components(clean, recipe.clean_min_component_pixels)

    return clean


def release_boundary(clean, surface, excluded, width):
    """Feather the texture update into the frontal boundary while protecting ears and eyes."""
    outside = surface & ~clean
    released = clean & (ndimage.distance_transform_edt(~outside) <= width) & ~excluded
    protected = clean & ~released
    linear = np.clip((ndimage.distance_transform_edt(~protected) - 1.0) / width, 0.0, 1.0)
    weights = outside.astype(np.float64)
    values = linear[released]
    weights[released] = values * values * (3.0 - 2.0 * values)
    return protected, weights, outside | released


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


def prepare_uv_protection(context: TargetPreprocessContext) -> None:
    paths, recipe = context.paths, context.recipe
    with Image.open(paths.front_refit_texture) as image:
        size = image.size
    with Image.open(paths.front_projection_coverage) as image:
        raw = np.asarray(image.convert("L").resize(size, Image.Resampling.NEAREST)) >= 128
    keys = recipe.inward_release_exclusions.split(",") if recipe.inward_release_exclusions else []
    with np.load(context.assets.uv_masks, allow_pickle=False) as archive:
        masks = {name: np.asarray(archive[name], dtype=bool) for name in dict.fromkeys((*SURFACE_KEYS, *keys))}
    surface = np.zeros_like(raw)
    for name in SURFACE_KEYS:
        if masks[name].shape != raw.shape:
            raise ValueError(f"UV mask {name} has shape {masks[name].shape}, expected {raw.shape}")
        surface |= masks[name]
    excluded = np.zeros_like(raw)
    for name in keys:
        mask = masks[name]
        if mask.shape != raw.shape:
            image = Image.fromarray(mask.astype(np.uint8) * 255)
            mask = np.asarray(image.resize(size, Image.Resampling.NEAREST)) > 127
        excluded |= mask

    clean = clean_front_region(raw, surface, recipe)
    protected, weight, checker = release_boundary(clean, surface, excluded, max(recipe.inward_release_width, 1.0))
    paths.protected_uv.mkdir(parents=True, exist_ok=True)
    paths.checker.mkdir(parents=True, exist_ok=True)
    Image.fromarray(protected.astype(np.uint8) * 255).save(paths.protect_mask)
    Image.fromarray(np.clip(weight * 255.0 + 0.5, 0, 255).astype(np.uint8)).save(paths.consensus_update_mask)
    Image.fromarray(checker.astype(np.uint8) * 255).convert("RGB").save(paths.checker_texture)
    _write_mask_obj(paths.front_refit_mesh, paths.checker_mesh, paths.checker_texture)
