"""Fit and check the SAM-outline-to-LiDAR area factor, leaving one road out at a time.

The visible outline (SAM) includes a pothole's shallow sloping edges; LiDAR
counts only the part more than 2 cm below the road. One scale factor links
the two. It is fit on every road but one and tested on the road left out,
so the reported error is honest. The factor fit on all roads is saved.

python scripts/calibrate_area.py results/day2_7_sam/potholes.csv results/5_sw_sam/potholes.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

frames = [pd.read_csv(p).assign(road=Path(p).parent.name) for p in sys.argv[1:]]
d = pd.concat(frames, ignore_index=True).dropna(subset=["sam_area_m2", "gt_area_m2"])
d = d[(d.sam_area_m2 > 0) & (d.gt_area_m2 > 0)]

errs, per_road = [], []
for road in d.road.unique():
    train, test = d[d.road != road], d[d.road == road]
    k = float(np.median(train.gt_area_m2 / train.sam_area_m2))
    r = k * test.sam_area_m2 / test.gt_area_m2
    errs += list(np.abs(r - 1))
    per_road.append(dict(held_out=road, factor_from_others=round(k, 3), n=len(test),
                         median_abs_err_pct=round(100 * np.median(np.abs(r - 1)), 1),
                         within_30pct=round(100 * np.mean(np.abs(r - 1) < 0.3), 1)))
print(pd.DataFrame(per_road).to_markdown(index=False))
k_all = float(np.median(d.gt_area_m2 / d.sam_area_m2))
summary = dict(area_scale=round(k_all, 3), potholes=len(d), roads=int(d.road.nunique()),
               held_out_median_abs_err_pct=round(100 * float(np.median(errs)), 1),
               held_out_within_30pct=round(100 * float(np.mean(np.array(errs) < 0.3)), 1))
print(json.dumps(summary, indent=2))
out = Path(sys.argv[1]).parent.parent / "area_calibration.json"
out.write_text(json.dumps(summary, indent=2))
print(f"saved {out}  (pass --area-scale {k_all:.2f} to sam_area.py)")
