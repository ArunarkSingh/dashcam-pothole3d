"""Explain, box by box, why pothole measurements succeed or fail."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from pothole3d.card import CardSequence
from pothole3d.geometry import measure_in_box, split_box_and_ring

seq = CardSequence(sys.argv[1])
H = seq.intr.height
reasons = Counter()
print(f"{'frame':>5} {'box_y%':>6} {'range_m':>7} {'n_box':>6} {'n_ring':>6} {'area':>6} {'depth_cm':>8}  result")
for i in range(len(seq)):
    gt = seq.gt_points(i)
    if gt is None:
        continue
    pix = seq.project(gt)
    for _, box in seq.boxes(i, cls=0):
        inb, ring = split_box_and_ring(gt, pix, box)
        rng = float(np.median(np.linalg.norm(gt[inb], axis=1))) if inb.sum() else float("nan")
        m = measure_in_box(gt, pix, box)
        if not m.ok:
            res = m.note
        elif rng > 8:
            res = "ok but skipped: farther than 8 m"
        else:
            res = "ok, reliable" if m.reliable else "ok, low confidence"
        reasons[res] += 1
        yc = 100 * (box[1] + box[3]) / 2 / H
        print(f"{i:5d} {yc:6.0f} {rng:7.1f} {inb.sum():6d} {ring.sum():6d} "
              f"{m.area_m2:6.3f} {m.max_depth_m * 100:8.1f}  {res}")
print("\nsummary:")
for r, n in reasons.most_common():
    print(f"  {n:4d}  {r}")