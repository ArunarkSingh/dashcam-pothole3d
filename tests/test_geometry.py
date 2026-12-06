import numpy as np
import pytest

from pothole3d.geometry import measure_in_box
from pothole3d.scale import metric_scale_from_height
from pothole3d.synthetic import render_pothole


def _check(m, gt, area_tol=0.10, depth_tol=0.006):
    assert m.ok, m.note
    assert abs(m.area_m2 - gt["area_2cm_m2"]) / gt["area_2cm_m2"] < area_tol, (m.area_m2, gt)
    assert abs(m.max_depth_m - gt["depth_m"]) < depth_tol, (m.max_depth_m, gt)


@pytest.mark.parametrize("z", [3.0, 3.5, 4.0])
def test_metric_points_close_range(z):
    pts, pix, K, gt, box = render_pothole(centre=(0.3, z), seed=int(z))
    m = measure_in_box(pts, pix, box)
    _check(m, gt)
    assert m.reliable
    assert abs(m.camera_height_m - 1.4) < 0.02


def test_unknown_scale_recovered_by_camera_height():
    pts, pix, K, gt, box = render_pothole(centre=(0.3, 4.0), seed=1)
    pts_scaled = pts * 0.37  # reconstruction models return arbitrary scale
    s, _ = metric_scale_from_height(pts_scaled, pix, 518, 518, true_cam_height=1.4)
    m = measure_in_box(pts_scaled * s, pix, box)
    _check(m, gt)


def test_wrong_camera_height_scales_error_linearly():
    # A 5% height error gives ~5% length error and ~10% area error.
    pts, pix, K, gt, box = render_pothole(centre=(0.3, 4.0), seed=4)
    s, _ = metric_scale_from_height(pts, pix, 518, 518, true_cam_height=1.4 * 1.05)
    m = measure_in_box(pts * s, pix, box)
    ref = measure_in_box(pts, pix, box)
    assert abs(m.area_m2 / ref.area_m2 - 1.05 ** 2) < 0.03


def test_far_pothole_is_flagged_unreliable():
    pts, pix, K, gt, box = render_pothole(centre=(0.0, 10.0), seed=2)
    m = measure_in_box(pts, pix, box)
    assert not m.reliable


def test_flat_road_has_no_pothole():
    pts, pix, K, gt, box = render_pothole(depth=0.005, seed=3)
    m = measure_in_box(pts, pix, box)
    assert (not m.ok) or m.area_m2 < 0.02
