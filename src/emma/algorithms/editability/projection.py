"""Match projected FLAME faces and Gaussian centers to image-space hair labels."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def projected_hair(gaussians, camera, mask):
    """Sample the parser mask at the projected Gaussian centers."""
    xyz = gaussians.get_xyz.detach()
    clip = F.pad(xyz, (0, 1), value=1.0) @ camera.full_proj_transform.to(xyz)
    ndc = clip[:, :2] / clip[:, 3:].clamp_min(1e-8)
    height, width = mask.shape
    u = (ndc[:, 0] * 0.5 + 0.5) * (width - 1)
    v = (ndc[:, 1] * 0.5 + 0.5) * (height - 1)
    valid = (clip[:, 3] > 1e-6) & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
    x = u.round().long().clamp(0, width - 1)
    y = v.round().long().clamp(0, height - 1)
    return valid & mask[y, x]


def rasterize_face_ids(px, py, pz, faces, height, width):
    """Assign each covered pixel to its nearest triangle at the pixel center."""
    h, w = height, width
    face_id = np.full((h, w), -1, dtype=np.int32)
    zbuf = np.full((h, w), np.inf, dtype=np.float32)
    eps = 1e-4
    for fidx, tri in enumerate(faces):
        xs = px[tri]
        ys = py[tri]
        zs = pz[tri]
        if not np.all(np.isfinite(xs)) or not np.all(np.isfinite(ys)) or not np.all(np.isfinite(zs)):
            continue
        x0, x1 = max(0, int(np.floor(xs.min()))), min(w - 1, int(np.ceil(xs.max())))
        y0, y1 = max(0, int(np.floor(ys.min()))), min(h - 1, int(np.ceil(ys.max())))
        if x1 < x0 or y1 < y0:
            continue
        xa, xb, xc = xs
        ya, yb, yc = ys
        za, zb, zc = zs
        denom = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        if abs(float(denom)) < 1e-12:
            continue
        gx, gy = np.meshgrid(
            np.arange(x0, x1 + 1, dtype=np.float32) + 0.5,
            np.arange(y0, y1 + 1, dtype=np.float32) + 0.5,
        )
        wa = ((yb - yc) * (gx - xc) + (xc - xb) * (gy - yc)) / denom
        wb = ((yc - ya) * (gx - xc) + (xa - xc) * (gy - yc)) / denom
        wc = 1.0 - wa - wb
        inside = (wa >= -eps) & (wb >= -eps) & (wc >= -eps)
        if not inside.any():
            continue
        zz = wa * za + wb * zb + wc * zc
        sub_z = zbuf[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (zz < sub_z)
        if upd.any():
            sub_id = face_id[y0:y1 + 1, x0:x1 + 1]
            sub_z[upd] = zz[upd]
            sub_id[upd] = int(fidx)
    return face_id


def matching_face_ids(vertices, faces, camera, silhouette):
    """Choose the raster orientation with the best overlap with the rendered alpha."""
    height, width = int(camera.image_height), int(camera.image_width)
    if silhouette.shape != (height, width):
        silhouette = np.asarray(Image.fromarray(silhouette).resize((width, height), Image.Resampling.NEAREST))

    transform = camera.full_proj_transform.float()
    xyz = torch.as_tensor(vertices, device=transform.device, dtype=torch.float32)
    clip = F.pad(xyz, (0, 1), value=1.0) @ transform
    ndc = clip[:, :3] / clip[:, 3:].clamp_min(1e-8)
    u, v = (ndc[:, :2] * 0.5 + 0.5).unbind(1)
    x = (u * (width - 1)).cpu().numpy()
    y = (v * (height - 1)).cpu().numpy()
    flipped_x = ((1.0 - u) * (width - 1)).cpu().numpy()
    flipped_y = ((1.0 - v) * (height - 1)).cpu().numpy()
    depth = ndc[:, 2].cpu().numpy()

    # Preserve orientation priority when silhouettes tie.
    best_iou = -1
    for px, py in ((x, flipped_y), (x, y), (flipped_x, flipped_y), (flipped_x, y)):
        ids = rasterize_face_ids(px, py, depth, faces, height, width)
        visible = ids >= 0
        iou = (visible & silhouette).sum() / max((visible | silhouette).sum(), 1)
        if iou > best_iou:
            best_iou, best_ids = iou, ids
    return best_ids
