"""Re-apply the depth decision rule to existing results, without rerunning the sweep, VGGT or SAM.

Rewrites the hybrid_* and final_depth_m / final_confidence columns in place
(a copy of the original is kept as potholes_before_fusion.csv).

python scripts/apply_fusion.py results/day2_7_sam/potholes.csv results/5_sw_sam/potholes.csv
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from pothole3d.fusion import choose_row

ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="+")
ap.add_argument("--hybrid-thr", type=float, default=0.5)
ap.add_argument("--agree-cm", type=float, default=2.0)
a = ap.parse_args()

for path in map(Path, a.csv):
    d = pd.read_csv(path)
    backup = path.with_name("potholes_before_fusion.csv")
    if not backup.exists():
        shutil.copy(path, backup)
    out = []
    for _, r in d.iterrows():
        c = choose_row(r.to_dict(), a.hybrid_thr, a.agree_cm)
        r = r.copy()
        r["hybrid_depth_m"], r["hybrid_area_m2"], r["hybrid_method"] = c.depth_m, c.area_m2, c.method
        r["hybrid_confidence"], r["hybrid_reason"] = c.confidence, c.reason
        if "final_depth_m" in d:
            r["final_depth_m"], r["final_confidence"] = c.depth_m, c.confidence
        out.append(r)
        err = (c.depth_m - r["gt_depth_m"]) * 100 if "gt_depth_m" in r else float("nan")
        print(f"{path.parent.name} pothole {int(r['pid']):2d}: {c.method:5s} {c.confidence:9s} "
              f"error {err:+5.1f} cm  ({c.reason})")
    pd.DataFrame(out).to_csv(path, index=False)
    print(f"updated {path}\n")
