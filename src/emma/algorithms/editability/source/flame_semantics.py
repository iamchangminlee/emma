"""Qualified FLAME semantic-face taxonomy for source-avatar maps."""

from __future__ import annotations

import numpy as np
import torch


FINE_NAMES = [
    "eye_left",
    "eye_right",
    "eyelid_left",
    "eyelid_right",
    "eye_center",
    "lip_upper_outer",
    "lip_lower_outer",
    "lip_inner",
    "lips_main",
    "nose",
    "forehead",
    "ear_left",
    "ear_right",
    "ear_center",
    "neck_upper",
    "neck_lower",
    "neck_base",
    "neck",
    "scalp",
    "hair",
    "face_rest",
    "teeth",
]


@torch.no_grad()
def canonical_fine_face_labels(faces: np.ndarray) -> np.ndarray:
    """Return the runtime FLAME fine taxonomy with teeth split explicitly."""
    model = FlameGaussianModel(3)
    model.faces = model.flame_model.faces
    model.init_template_segmentation_from_flame_mask()

    runtime_names = list(model.seg_names)
    expected_names = FINE_NAMES[:-1]
    if runtime_names != expected_names:
        raise RuntimeError(
            f"Runtime FLAME taxonomy changed: expected {expected_names}, got {runtime_names}"
        )

    runtime_faces = model.flame_model.faces.detach().long().cpu().numpy().astype(np.int64)
    faces = np.asarray(faces, dtype=np.int64)
    if runtime_faces.shape != faces.shape or not np.array_equal(runtime_faces, faces):
        raise RuntimeError("Checkpoint FLAME topology does not match the runtime semantic face table")

    face_fine = model.seg_face_labels.detach().long().cpu().numpy().astype(np.int64).copy()
    teeth_mask = model.flame_model.teeth_mask.detach().bool().cpu().numpy()
    if teeth_mask.shape[0] != face_fine.shape[0] or not teeth_mask.any():
        raise RuntimeError("Runtime FLAME teeth face mask is missing or incompatible")
    face_fine[teeth_mask] = FINE_NAMES.index("teeth")
    return face_fine


__all__ = ["FINE_NAMES", "canonical_fine_face_labels"]
