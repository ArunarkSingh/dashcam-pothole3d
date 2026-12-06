"""Pothole area from a SAM 2 outline projected onto the road plane.

Area comes from appearance (the outline), depth comes from geometry, so
depth noise no longer smears the area.

Install on the GPU machine:
    set SAM2_BUILD_CUDA=0
    pip install --no-deps git+https://github.com/facebookresearch/sam2.git
    pip install hydra-core iopath
"""
from __future__ import annotations

import cv2
import numpy as np


class SamOutliner:
    """Box-prompted SAM 2 masks. The model is loaded on first use."""

    def __init__(self, model_id="facebook/sam2.1-hiera-small", device=None):
        self.model_id = model_id
        self.device = device
        self._pred = None

    def _load(self):
        import torch
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._pred = SAM2ImagePredictor.from_pretrained(self.model_id, device=self.device)

    def outline(self, img_bgr, box, context=1.5, clip_pad=0.15):
        """Mask (H, W bool) of the pothole inside box = (x0, y0, x1, y1).

        The image is cropped to the box plus `context` box-sizes of road on
        each side, so a small pothole gets more of SAM's input resolution.
        The mask is clipped to the box grown by `clip_pad` so it cannot leak
        far along cracks or road edges.
        """
        import torch
        if self._pred is None:
            self._load()
        H, W = img_bgr.shape[:2]
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        cx0, cy0 = int(max(0, x0 - context * bw)), int(max(0, y0 - context * max(bh, 0.4 * bw)))
        cx1, cy1 = int(min(W, x1 + context * bw)), int(min(H, y1 + context * max(bh, 0.4 * bw)))
        crop = cv2.cvtColor(img_bgr[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB)
        b = np.array([x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0], np.float32)
        use_amp = self.device == "cuda"
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            self._pred.set_image(crop)
            masks, scores, _ = self._pred.predict(box=b, multimask_output=False)
        m = np.zeros((H, W), bool)
        m[cy0:cy1, cx0:cx1] = np.asarray(masks[0]) > 0.5
        gx0, gy0 = int(max(0, x0 - clip_pad * bw)), int(max(0, y0 - clip_pad * bh))
        gx1, gy1 = int(min(W, x1 + clip_pad * bw)), int(min(H, y1 + clip_pad * bh))
        clip = np.zeros_like(m)
        clip[gy0:gy1, gx0:gx1] = True
        return m & clip, float(np.asarray(scores).ravel()[0])


def mask_area_on_plane(mask, K, n, d):
    """Area (m^2) of the largest blob in mask, measured on the road plane n.X = d.

    n: unit road normal in the camera frame pointing at the road; d: camera height.
    Every masked pixel is projected onto the road as a small quadrilateral
    (its four corners), and the quadrilateral areas are summed. This is exact
    for a planar road and has no half-pixel bias at the outline.
    """
    m = mask.astype(np.uint8)
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if nlab < 2:
        return 0.0, None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[k, :4]
    blob = lab[y:y + h, x:x + w] == k
    # ground position of every pixel corner in the blob's bounding box
    u, v = np.meshgrid(np.arange(x, x + w + 1, dtype=np.float64), np.arange(y, y + h + 1, dtype=np.float64))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    denom = rays @ n
    if np.any(denom[np.pad(blob, ((0, 1), (0, 1)), mode="edge")] <= 1e-6):
        return float("nan"), None                    # reaches above the horizon
    X = rays * (d / np.where(denom > 1e-6, denom, np.nan))[..., None]
    a = np.array([1.0, 0.0, 0.0]) - n[0] * n
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    P, Q = X @ a, X @ b                               # plane coordinates of the corners
    # quad area via the cross product of its diagonals
    d1x, d1y = P[1:, 1:] - P[:-1, :-1], Q[1:, 1:] - Q[:-1, :-1]
    d2x, d2y = P[:-1, 1:] - P[1:, :-1], Q[:-1, 1:] - Q[1:, :-1]
    cell = 0.5 * np.abs(d1x * d2y - d1y * d2x)
    return float(np.nansum(cell[blob])), X
