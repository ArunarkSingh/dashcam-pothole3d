"""Compare how deep VGGT sees each pothole with and without cropping, against LiDAR.

python scripts/mono_probe.py <sequence> --cam-height 1.82 --frames 22 91
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from pothole3d.card import CardSequence
from pothole3d.geometry import fit_plane_ransac, measure_in_box, split_box_and_ring
from pothole3d.recon import make_crop, neighbour_indices, reconstruct
from pothole3d.scale import metric_scale_from_height

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--cam-height", type=float, required=True)
ap.add_argument("--frames", type=int, nargs="+", required=True, help="frame indices to probe")
ap.add_argument("--crops", type=int, nargs="+", default=[0, 1036, 778], help="0 = full frame")
ap.add_argument("--hood-y", type=float, default=0.72)
ap.add_argument("--known-k", action="store_true", help="also run each crop with the calibrated focal length")
a = ap.parse_args()


def box_stats(points, pix, box):
    """Road noise (robust std) and how far below the local road the box goes, in cm."""
    inb, ring = split_box_and_ring(points, pix, box)
    if inb.sum() < 20 or ring.sum() < 50:
        return None
    pts_r = points[ring]
    plane, inl = fit_plane_ransac(pts_r, thresh=0.015)
    r = plane.signed_dist(pts_r[inl])
    noise = 1.4826 * np.median(np.abs(r - np.median(r)))
    below = -plane.signed_dist(points[inb])
    return dict(n=int(inb.sum()), noise=noise * 100, p95=np.percentile(below, 95) * 100,
                p99=np.percentile(below, 99) * 100, n2=int((below > 0.02).sum()))


seq = CardSequence(a.seq)
print(f"{'frame':>5} {'source':>12} {'px_in_box':>9} {'noise_cm':>8} {'p95_cm':>7} {'p99_cm':>7} "
      f"{'n>2cm':>6} {'area_m2':>8} {'depth_cm':>8} {'secs':>5}")
for i in a.frames:
    boxes = seq.boxes(i, cls=0)
    gt = seq.gt_points(i)
    if not boxes or gt is None:
        print(f"{i:5d} skipped (no box or no LiDAR)")
        continue
    _, box = boxes[0]
    pix_gt = seq.project(gt)
    st = box_stats(gt, pix_gt, box)
    m = measure_in_box(gt, pix_gt, box)
    print(f"{i:5d} {'LiDAR':>12} {st['n']:9d} {st['noise']:8.2f} {st['p95']:7.2f} {st['p99']:7.2f} "
          f"{st['n2']:6d} {m.area_m2:8.3f} {m.max_depth_m * 100:8.2f} {'':>5}   range {m.range_m:4.1f} m")

    idx = neighbour_indices(i, seq.timestamps, 3, 3)
    frames = [seq.image(j) for j in idx]
    Hi, Wi = frames[0].shape[:2]
    configs = [(cw, False) for cw in a.crops] + ([(cw, True) for cw in a.crops] if a.known_k else [])
    for cw, kk in configs:
        t = time.time()
        Kk = seq.intr.K if kk else None
        if cw:
            crop = make_crop(box, Wi, Hi, cw, bottom_frac=a.hood_y)
            rec = reconstruct(frames, crop=crop, K_known=Kk)
            label = f"crop {cw}" + ("+K" if kk else "")
        else:
            rec = reconstruct(frames, K_known=Kk)
            rec["points"][rec["pix"][:, 1] > a.hood_y * rec["size"][0]] = np.nan
            label = "full" + ("+K" if kk else "")
        secs = time.time() - t
        sx, sy = rec["scale_xy"]
        ox, oy = rec["offset_xy"]
        box_r = ((box[0] - ox) * sx, (box[1] - oy) * sy, (box[2] - ox) * sx, (box[3] - oy) * sy)
        H, W = rec["size"]
        inb, _ = split_box_and_ring(rec["points"], rec["pix"], box_r, ring=0.2)
        s, _ = metric_scale_from_height(rec["points"], rec["pix"], H, W, a.cam_height, exclude=inb)
        pts = rec["points"] * s
        st = box_stats(pts, rec["pix"], box_r)
        m = measure_in_box(pts, rec["pix"], box_r)
        if st is None:
            print(f"{i:5d} {label:>12}  too few pixels in box")
            continue
        print(f"{i:5d} {label:>12} {st['n']:9d} {st['noise']:8.2f} {st['p95']:7.2f} {st['p99']:7.2f} "
              f"{st['n2']:6d} {m.area_m2:8.3f} {m.max_depth_m * 100:8.2f} {secs:5.1f}"
              f"   range {m.range_m:4.1f} m  fx pred/true {rec['K_pred'][0, 0]:.0f}/{rec['K_used'][0, 0] if kk else seq.intr.K[0, 0] * rec['scale_xy'][0]:.0f}")
