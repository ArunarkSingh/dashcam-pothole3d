import numpy as np

from pothole3d.geometry import measure_in_box, measure_in_mask, split_by_mask
from pothole3d.masks import load_mask, save_mask
from pothole3d.synthetic import render_pothole


def _ellipse_in_box(box, H, W):
    x0, y0, x1, y1 = box
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1


def _scene(z=3.5, seed=5):
    pts, pix, K, gt, box = render_pothole(centre=(0.3, z), seed=seed)
    H, W = int(pix[:, 1].max()) + 1, int(pix[:, 0].max()) + 1
    return pts, pix, gt, box, _ellipse_in_box(box, H, W)


def test_mask_depth_matches_truth_and_box():
    pts, pix, gt, box, mask = _scene()
    m = measure_in_mask(pts, pix, mask)
    b = measure_in_box(pts, pix, box)
    assert m.ok, m.note
    assert abs(m.max_depth_m - gt["depth_m"]) < 0.006, (m.max_depth_m, gt)
    assert abs(m.max_depth_m - b.max_depth_m) < 0.005


def test_road_points_stay_clear_of_the_mask():
    pts, pix, gt, box, mask = _scene()
    inside, road = split_by_mask(pts, pix, mask, road_gap=0.15)
    assert inside.sum() > 100 and road.sum() > 1000
    assert not (inside & road).any()
    u, v = pix[road, 0].astype(int), pix[road, 1].astype(int)
    assert not mask[v, u].any()


def test_empty_mask_gives_no_points():
    pts, pix, gt, box, mask = _scene()
    inside, road = split_by_mask(pts, pix, np.zeros_like(mask))
    assert inside.sum() == 0 and road.sum() == 0


def test_mask_file_round_trip(tmp_path):
    m = np.zeros((40, 60), bool)
    m[10:20, 15:45] = True
    save_mask(tmp_path, "cam_1_123", 7, m)
    back = load_mask(tmp_path, "cam_1_123", 7)
    assert back is not None and (back == m).all()
    assert load_mask(tmp_path, "cam_1_123", 8) is None
    big = load_mask(tmp_path, "cam_1_123", 7, shape=(80, 120))
    assert big.shape == (80, 120) and big.sum() == 4 * m.sum()


def test_mask_to_net_follows_crop_and_resize():
    from pothole3d.recon import mask_to_net
    H, W = 2252, 2248
    m = np.zeros((H, W), bool)
    m[1400:1480, 1000:1160] = True                       # 160 x 80 px pothole in the full frame
    rec = dict(size=(336, 518), scale_xy=(518 / 640, 336 / 416), offset_xy=(800, 1239))
    mn = mask_to_net(m, rec)
    assert mn.shape == (336, 518)
    ys, xs = np.nonzero(mn)
    sx, sy = rec["scale_xy"]
    assert abs(xs.min() - (1000 - 800) * sx) <= 2 and abs(ys.min() - (1400 - 1239) * sy) <= 2
    assert abs(mn.sum() / (160 * 80 * sx * sy) - 1) < 0.05
