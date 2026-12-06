"""Try the road plane sweep on a few CARD frames and compare with LiDAR.

python scripts/sweep_probe.py <sequence> --frames 22 25 92
Needs calib.json in the sequence folder (run scripts/calibrate_height.py first).
Saves a height-map picture per frame in results/sweep_probe/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from pothole3d.card import CardSequence
from pothole3d.geometry import measure_in_box
from pothole3d.recon import neighbour_indices
from pothole3d.sweep import estimate_poses_robust, height_map_to_points, plane_sweep, roi_for_box

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--frames", type=int, nargs="+", required=True)
ap.add_argument("--wins", type=int, nargs="+", default=[9, 15], help="matching window sizes to try")
ap.add_argument("--hood-y", type=float, default=0.735)
ap.add_argument("--out", default="results/sweep_probe")
a = ap.parse_args()

seq = CardSequence(a.seq)
K = seq.intr.K
calib = json.loads((seq.root / "calib.json").read_text())
cam_h, road_n = calib["cam_height"], np.array(calib["road_normal"])
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def colour(delta, lim=0.06):
    """Height map picture: blue = below road, white = level, red = above, grey = no match."""
    v = np.clip(np.nan_to_num(delta, nan=0) / lim, -1, 1)
    below, above = np.clip(v, 0, 1), np.clip(-v, 0, 1)
    img = np.empty(delta.shape + (3,), np.uint8)
    img[..., 0] = 255 * (1 - above)
    img[..., 1] = 255 * (1 - below - above).clip(0, 1)
    img[..., 2] = 255 * (1 - below)
    img[~np.isfinite(delta)] = 60
    return img


print(f"camera height {cam_h:.3f} m, road normal {np.round(road_n, 3).tolist()}")
print(f"{'frame':>5} {'source':>10} {'area_m2':>8} {'depth_cm':>8} {'range_m':>7} {'valid%':>6} {'neighbours ok':>13} {'secs':>5}")
for i in a.frames:
    boxes = seq.boxes(i, cls=0)
    gt = seq.gt_points(i)
    if not boxes or gt is None:
        print(f"{i:5d} skipped (no pothole box or no LiDAR)")
        continue
    _, box = boxes[0]
    m = measure_in_box(gt, seq.project(gt), box)
    print(f"{i:5d} {'LiDAR':>10} {m.area_m2:8.3f} {m.max_depth_m * 100:8.2f} {m.range_m:7.1f}")
    if box[3] > (a.hood_y - 0.04) * seq.intr.height:
        print(f"{i:5d} {'sweep':>10}  skipped: pothole is at the hood line, pick an earlier frame")
        continue

    t = time.time()
    idx = neighbour_indices(i, seq.timestamps, 3, 3)
    ref = seq.image(i)
    nbs = [seq.image(j) for j in idx[1:]]
    poses = estimate_poses_robust(ref, nbs, K, road_n, [b for _, b in boxes], hood_y=a.hood_y)
    t_pose = time.time() - t
    ok = f"{sum(p is not None for p in poses)}/{len(poses)}"
    roi = roi_for_box(box, ref.shape, max_y=a.hood_y * ref.shape[0])
    for win in a.wins:
        t = time.time()
        delta, score, n = plane_sweep(ref, nbs, poses, K, cam_h, roi, win=win, hood_y=a.hood_y, refine_box=box)
        if delta is None:
            print(f"{i:5d} {'sweep w' + str(win):>10}  failed: fewer than 2 neighbour frames usable ({ok})")
            continue
        pts, pix = height_map_to_points(delta, roi, K, n, cam_h)
        ms = measure_in_box(pts, pix, box)
        print(f"{i:5d} {'sweep w' + str(win):>10} {ms.area_m2:8.3f} {ms.max_depth_m * 100:8.2f} {ms.range_m:7.1f} "
              f"{np.isfinite(delta).mean() * 100:6.0f} {ok:>13} {t_pose + time.time() - t:5.1f}"
              + ("" if ms.ok else f"   ({ms.note})"))
        x0, y0, x1, y1 = roi
        crop = ref[y0:y1, x0:x1].copy()
        hm = colour(delta)
        bx = [int(box[0] - x0), int(box[1] - y0), int(box[2] - x0), int(box[3] - y0)]
        for im in (crop, hm):
            cv2.rectangle(im, (bx[0], bx[1]), (bx[2], bx[3]), (0, 200, 255), 2)
        pic = np.hstack([crop, hm])
        cv2.imwrite(str(out / f"f{i:05d}_w{win}.png"), cv2.resize(pic, None, fx=900 / pic.shape[1], fy=900 / pic.shape[1]))
print(f"\nheight maps saved in {out} (blue = below road, white = level, red = above, grey = no match)")
