"""Outline-to-area geometry (SAM itself is not needed for this test)."""
import numpy as np

from pothole3d.sam_area import mask_area_on_plane
from pothole3d.synthetic_views import pitch_matrix


def _ellipse_mask(K, R, h, centre, radii, W=1124, H=1126):
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    rw = rays @ R.T
    t = np.where(rw[..., 1] > 1e-6, h / np.where(rw[..., 1] > 1e-6, rw[..., 1], 1), np.nan)
    x, z = rw[..., 0] * t, rw[..., 2] * t
    return ((x - centre[0]) / radii[0]) ** 2 + ((z - centre[1]) / radii[1]) ** 2 <= 1


def test_ellipse_area_on_road():
    K = np.array([[777.0, 0, 562], [0, 777.0, 563], [0, 0, 1]])
    R = pitch_matrix(6.0)
    n = R.T @ np.array([0, 1.0, 0])
    for centre, radii in [((0.3, 5.5), (0.30, 0.22)), ((-0.5, 7.5), (0.45, 0.30))]:
        m = _ellipse_mask(K, R, 1.82, centre, radii)
        area, _ = mask_area_on_plane(m, K, n, 1.82)
        true = np.pi * radii[0] * radii[1]
        assert abs(area / true - 1) < 0.08, (area, true)


def test_wrong_height_scales_area_quadratically():
    K = np.array([[777.0, 0, 562], [0, 777.0, 563], [0, 0, 1]])
    R = pitch_matrix(6.0)
    n = R.T @ np.array([0, 1.0, 0])
    m = _ellipse_mask(K, R, 1.82, (0.3, 6.0), (0.3, 0.22))
    a1, _ = mask_area_on_plane(m, K, n, 1.82)
    a2, _ = mask_area_on_plane(m, K, n, 1.82 * 1.05)
    assert abs(a2 / a1 - 1.05 ** 2) < 0.01
