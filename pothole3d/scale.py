"""Recover metric scale for an up-to-scale reconstruction using camera height."""
from __future__ import annotations

import numpy as np

from .geometry import fit_plane_ransac


def road_region_mask(pix: np.ndarray, H: int, W: int, *,
                     y_frac=(0.6, 0.95), x_frac=(0.25, 0.75)) -> np.ndarray:
    """Pixels likely to be road: lower-centre of the image."""
    return ((pix[:, 1] >= y_frac[0] * H) & (pix[:, 1] < y_frac[1] * H) &
            (pix[:, 0] >= x_frac[0] * W) & (pix[:, 0] < x_frac[1] * W))


def metric_scale_from_height(points: np.ndarray, pix: np.ndarray, H: int, W: int,
                             true_cam_height: float, exclude=None, **region_kw):
    """Return (scale, plane) so that points * scale is metric.

    Fits the road plane in the lower-centre region (optionally excluding
    pothole pixels), then scales so camera-to-road distance = true height.
    """
    m = road_region_mask(pix, H, W, **region_kw) & np.isfinite(points).all(1)
    if exclude is not None:
        m &= ~exclude
    pts = points[m]
    # threshold relative to the scene's own scale
    med = np.median(np.linalg.norm(pts, axis=1))
    plane, _ = fit_plane_ransac(pts, thresh=0.004 * med)
    return true_cam_height / plane.camera_height, plane
