"""Plane sweep on a small synthetic drive: camera motion and pothole depth."""
import numpy as np
import pytest

from pothole3d.geometry import measure_in_box
from pothole3d.sweep import estimate_poses, height_map_to_points, plane_sweep, roi_for_box
from pothole3d.synthetic_views import ground_truth, make_texture, pitch_matrix, pothole_box, render_view

C, RAD, D, HCAM = (0.3, 5.5), (0.30, 0.22), 0.045, 1.82
ZS = [0.0, -1.6, -0.8, 0.8]   # reference frame, two earlier frames, one later


@pytest.fixture(scope="module")
def drive():
    tex = make_texture(seed=3)
    views = [render_view(z, tex=tex, centre=C, radii=RAD, depth=D)[0] for z in ZS]
    K = np.array([[777.0, 0, 562], [0, 777.0, 563], [0, 0, 1]])
    return views, K


def test_camera_motion_from_road(drive):
    views, K = drive
    box = pothole_box(0.0, K, C, RAD)
    poses, _ = estimate_poses(views[0], views[1:], [box], K)
    R = pitch_matrix(6.0)
    for z, p in zip(ZS[1:], poses):
        if p is None:
            continue
        t_true = R.T @ np.array([0, 0, -z]) / HCAM
        assert np.linalg.norm(p.t_d - t_true) / np.linalg.norm(t_true) < 0.05
    assert sum(p is not None for p in poses) >= 2


def test_sweep_measures_pothole(drive):
    views, K = drive
    box = pothole_box(0.0, K, C, RAD)
    poses, _ = estimate_poses(views[0], views[1:], [box], K)
    roi = roi_for_box(box, views[0].shape)
    delta, score, n = plane_sweep(views[0], views[1:], poses, K, HCAM, roi, win=7)
    pts, pix = height_map_to_points(delta, roi, K, n, HCAM)
    m = measure_in_box(pts, pix, box)
    gt = ground_truth(C, RAD, D)
    assert m.ok
    assert abs(m.max_depth_m - D) < 0.01                      # within 1 cm
    assert abs(m.area_m2 / gt["area_2cm_m2"] - 1) < 0.35       # half resolution: loose


def test_robust_poses_and_dense_alignment(drive):
    from pothole3d.sweep import estimate_poses_robust
    views, K = drive
    box = pothole_box(0.0, K, C, RAD)
    n = pitch_matrix(6.0).T @ np.array([0, 1.0, 0])
    poses = estimate_poses_robust(views[0], views[1:], K, n, [box], hood_y=0.99, sky_y=0.45)
    assert sum(p is not None for p in poses) >= 2
    roi = roi_for_box(box, views[0].shape)
    delta, score, nn = plane_sweep(views[0], views[1:], poses, K, HCAM, roi, win=9, refine_box=box)
    pts, pix = height_map_to_points(delta, roi, K, nn, HCAM)
    m = measure_in_box(pts, pix, box)
    assert m.ok and abs(m.max_depth_m - D) < 0.01


def test_features_inside_mask_survive_busy_background():
    """Regression: the SIFT feature cap must not be used up outside the mask."""
    import cv2
    from pothole3d.sweep import _detect
    rng = np.random.default_rng(0)
    H, W = 1200, 1200
    img = np.full((H, W), 128, np.uint8)
    busy = (rng.random((H // 2, W)) > 0.5).astype(np.uint8) * 255          # harsh texture on top ("trees")
    img[: H // 2] = cv2.resize(cv2.resize(busy, (W // 4, H // 8), interpolation=cv2.INTER_NEAREST), (W, H // 2),
                               interpolation=cv2.INTER_NEAREST)
    road = cv2.GaussianBlur((rng.random((H // 2, W)) * 60 + 100).astype(np.uint8), (5, 5), 0)  # mild texture below
    img[H // 2:] = road
    mask = np.zeros((H, W), np.uint8)
    mask[int(0.55 * H):int(0.95 * H)] = 255
    k, d = _detect(img, mask)
    assert len(k) > 200
    ys = np.array([p.pt[1] for p in k])
    assert ys.min() >= 0.55 * H - 1 and ys.max() <= 0.95 * H + 1


def test_several_windows_in_one_pass_match_single_runs(drive):
    views, K = drive
    box = pothole_box(0.0, K, C, RAD)
    poses, _ = estimate_poses(views[0], views[1:], [box], K)
    roi = roi_for_box(box, views[0].shape)
    single = plane_sweep(views[0], views[1:], poses, K, HCAM, roi, win=7)
    multi = plane_sweep(views[0], views[1:], poses, K, HCAM, roi, win=[7, (11, 5)])
    assert set(multi) == {7, (11, 5)}
    d1, d2 = single[0], multi[7][0]
    assert np.array_equal(np.isnan(d1), np.isnan(d2)) and np.allclose(d1[~np.isnan(d1)], d2[~np.isnan(d2)])
    wide = multi[(11, 5)][0]
    pts, pix = height_map_to_points(wide, roi, K, multi[(11, 5)][2], HCAM)
    m = measure_in_box(pts, pix, box)
    assert m.ok and abs(m.max_depth_m - D) < 0.01
