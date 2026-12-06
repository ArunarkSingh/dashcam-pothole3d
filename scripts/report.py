"""Compare camera-only measurements to the LiDAR reference.

python scripts/report.py results/run_a/measurements.csv [more.csv ...]
Summary and plot are written next to the first csv.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df_all = pd.concat([pd.read_csv(p) for p in sys.argv[1:]], ignore_index=True)
out = Path(sys.argv[1]).parent
df_all = df_all[df_all.gt_ok == True].copy()
# only score potholes the LiDAR says are real dips (enough points, at least 2.5 cm deep)
real = (df_all.gt_n_points >= 150) & (df_all.gt_max_depth_m >= 0.025)
df_all = df_all[real]
n_total = len(df_all)
det = df_all[df_all.mono_ok == True].copy()
print(f"LiDAR-confirmed potholes: {n_total}   detected by camera: {len(det)} ({100 * len(det) / max(n_total, 1):.0f}%)")
if det.empty:
    sys.exit("nothing detected; no error table")

det["area_err_pct"] = 100 * (det.mono_area_m2 - det.gt_area_m2) / det.gt_area_m2
det["depth_err_cm"] = 100 * (det.mono_max_depth_m - det.gt_max_depth_m)
det["range_bin"] = pd.cut(det.gt_range_m, [0, 5.5, 6.5, 8.0])


def summarise(g):
    return pd.Series(dict(
        n=len(g),
        area_bias_pct=g.area_err_pct.mean(),
        area_median_abs_err_pct=g.area_err_pct.abs().median(),
        depth_bias_cm=g.depth_err_cm.mean(),
        depth_median_abs_err_cm=g.depth_err_cm.abs().median()))


summary = det.groupby("range_bin", observed=True).apply(summarise)
summary.loc["all"] = summarise(det)
print(summary.round(1).to_markdown())
summary.round(2).to_csv(out / "summary.csv")

fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for k, (col, unit, mul) in enumerate([("area_m2", "m²", 1), ("max_depth_m", "cm", 100)]):
    g, m = det[f"gt_{col}"] * mul, det[f"mono_{col}"] * mul
    sc = ax[k].scatter(g, m, c=det.gt_range_m, cmap="viridis", s=18)
    lim = [0, max(g.max(), m.max()) * 1.1]
    ax[k].plot(lim, lim, "k--", lw=1)
    name = "area" if k == 0 else "depth"
    ax[k].set_xlabel(f"LiDAR {name} ({unit})")
    ax[k].set_ylabel(f"camera {name} ({unit})")
fig.colorbar(sc, ax=ax, label="range (m)")
fig.suptitle(f"camera vs LiDAR, {len(det)}/{n_total} potholes detected")
fig.savefig(out / "camera_vs_lidar.png", dpi=150, bbox_inches="tight")
print(f"saved {out / 'camera_vs_lidar.png'}")
