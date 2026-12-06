"""Score sequences by how many labelled potholes are real dips in the LiDAR."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from pothole3d.card import CardSequence
from pothole3d.geometry import fit_plane_ransac, split_box_and_ring

print(f"{'sequence':16s} {'boxes<10m':>9s} {'real dips':>9s} {'median p99 cm':>13s} {'max p99 cm':>10s}")
for name in sys.argv[1:]:
    seq = CardSequence(Path("data/card/germany_2days") / name)
    p99s, real = [], 0
    for i in range(len(seq)):
        if not seq._depth_path(seq.timestamps[i]).exists():
            continue
        gt = seq.gt_points(i)
        pix = seq.project(gt)
        for _, box in seq.boxes(i, cls=0):
            inb, ring = split_box_and_ring(gt, pix, box)
            if inb.sum() < 50 or ring.sum() < 50 or np.median(np.linalg.norm(gt[inb], axis=1)) > 10:
                continue
            plane, _ = fit_plane_ransac(gt[ring], thresh=0.015)
            below = -plane.signed_dist(gt[inb])
            p99s.append(np.percentile(below, 99) * 100)
            real += int((below > 0.02).sum() >= 50)
    if p99s:
        print(f"{name:16s} {len(p99s):9d} {real:9d} {np.median(p99s):13.2f} {max(p99s):10.2f}")
    else:
        print(f"{name:16s} no usable boxes")