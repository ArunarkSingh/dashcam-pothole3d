"""Pothole area from SAM 2 outlines, combined with the hybrid depth.

For each unique pothole, outline it with SAM 2 (prompted by its box) in the
same reference frames the depth step used, project each outline onto the
calibrated road plane, and take the median area. Depth comes from the
previous hybrid run (no sweep or VGGT rerun needed).

python scripts/sam_area.py data/card/germany_2days/germany_day2_7 --prev results/day2_7_hybrid/potholes.csv --out results/day2_7_sam
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pandas as pd

from pothole3d.card import CardSequence
from pothole3d.fusion import choose_row
from pothole3d.sam_area import SamOutliner, mask_area_on_plane
from pothole3d.tracks import label_box_near, lidar_potholes, select_refs

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--prev", required=True, help="potholes.csv from eval_potholes.py (hybrid depth)")
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="facebook/sam2.1-hiera-small")
ap.add_argument("--hood-y", type=float, default=0.735)
ap.add_argument("--max-refs", type=int, default=4)
ap.add_argument("--save-masks", type=int, default=12, help="save outline pictures for the first N potholes")
ap.add_argument("--area-scale", type=float, default=0.68,
                help="SAM outline area x this = area deeper than 2 cm (fit across roads by calibrate_area.py)")
ap.add_argument("--hybrid-thr", type=float, default=0.5)
ap.add_argument("--agree-cm", type=float, default=2.0)
a = ap.parse_args()

seq = CardSequence(a.seq)
K = seq.intr.K
calib = json.loads((seq.root / "calib.json").read_text())
cam_h, road_n = calib["cam_height"], np.array(calib["road_normal"])
prev = pd.read_csv(a.prev).set_index("pid")
out = Path(a.out)
(out / "masks").mkdir(parents=True, exist_ok=True)
sam = SamOutliner(a.model)

potholes = lidar_potholes(seq)
rows = []
for p in potholes:
    t0 = time.time()
    refs = select_refs(seq, p, hood_y=a.hood_y, max_refs=a.max_refs)
    areas, scores, pics = [], [], []
    for i, pbox, rng in refs:
        box = label_box_near(seq, i, pbox) or pbox
        img = seq.image(i)
        mask, score = sam.outline(img, box)
        area, _ = mask_area_on_plane(mask, K, road_n, cam_h)
        if np.isfinite(area) and area > 0:
            areas.append(area)
            scores.append(score)
        if p.pid < a.save_masks:
            x0, y0, x1, y1 = [int(v) for v in box]
            bw, bh = x1 - x0, y1 - y0
            cx0, cy0 = max(0, x0 - bw), max(0, y0 - 2 * bh)
            cx1, cy1 = min(img.shape[1], x1 + bw), min(img.shape[0], y1 + 2 * bh)
            vis = img.copy()
            vis[mask] = (0.5 * vis[mask] + [0, 0, 127]).astype(np.uint8)
            cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cnts, -1, (0, 0, 255), 2)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 220, 255), 2)
            crop = vis[cy0:cy1, cx0:cx1]
            crop = cv2.resize(crop, (400, int(400 * crop.shape[0] / max(crop.shape[1], 1))))
            cv2.putText(crop, f"{area:.3f} m2  {rng:.1f} m", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            pics.append(crop)
    if pics:
        h = max(c.shape[0] for c in pics)
        strip = np.hstack([cv2.copyMakeBorder(c, 0, h - c.shape[0], 0, 4, cv2.BORDER_CONSTANT) for c in pics])
        cv2.imwrite(str(out / "masks" / f"pothole{p.pid:02d}.jpg"), strip)

    row = dict(prev.loc[p.pid]) if p.pid in prev.index else {}
    row.update(pid=p.pid, gt_area_1cm_m2=p.gt_area_1cm, sam_n=len(areas),
               sam_area_m2=float(np.median(areas)) if areas else np.nan,
               sam_areas=";".join(f"{v:.3f}" for v in areas),
               sam_score=float(np.median(scores)) if scores else np.nan)
    # final answer: SAM outline for area, hybrid (sweep or VGGT) for depth
    row["final_area_m2"] = a.area_scale * row["sam_area_m2"]
    c = choose_row(row, a.hybrid_thr, a.agree_cm)
    row.update(hybrid_depth_m=c.depth_m, hybrid_area_m2=c.area_m2, hybrid_method=c.method,
               hybrid_confidence=c.confidence, hybrid_reason=c.reason)
    row["final_depth_m"] = c.depth_m
    row["final_confidence"] = c.confidence
    rows.append(row)
    print(f"pothole {p.pid:2d}: LiDAR area {p.gt_area:.3f} (1 cm: {p.gt_area_1cm:.3f}) m2 | "
          f"SAM {row['sam_area_m2']:.3f} m2 from {len(areas)} frames [{';'.join(f'{v:.2f}' for v in areas)}]"
          f"  [{time.time() - t0:.0f}s]", flush=True)

keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "pid", k))
with open(out / "potholes.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print(f"wrote {out / 'potholes.csv'}; outline pictures in {out / 'masks'}")
