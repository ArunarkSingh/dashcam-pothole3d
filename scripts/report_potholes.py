"""Summarise per-pothole results (from eval_potholes.py) against LiDAR.

python scripts/report_potholes.py results/day2_7_multi/potholes.csv results/5_sw_multi/potholes.csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pothole3d.fusion import choose_row

frames = []
for p in sys.argv[1:]:
    d = pd.read_csv(p)
    d["seq"] = Path(p).parent.name
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
out = Path(sys.argv[1]).parent


def summary(d, method):
    a, z = f"{method}_area_m2", f"{method}_depth_m"
    if a not in d:
        return None
    ok = d.dropna(subset=[a, z])
    ok = ok[(ok[a] > 0) & (ok[z] > 0)]
    if ok.empty:
        return dict(method=method, measured=f"0/{len(d)}")
    r = ok[a] / ok.gt_area_m2
    e = 100 * (ok[z] - ok.gt_depth_m)
    sev = lambda x: np.digitize(x, [0.025, 0.05])
    return dict(method=method, measured=f"{len(ok)}/{len(d)}",
                depth_median_abs_err_cm=e.abs().median(), depth_bias_cm=e.mean(),
                depth_corr=np.corrcoef(ok.gt_depth_m, ok[z])[0, 1] if len(ok) > 2 else np.nan,
                depth_band_agree_pct=100 * (sev(ok.gt_depth_m) == sev(ok[z])).mean(),
                area_median_abs_err_pct=100 * (r - 1).abs().median(),
                area_bias_pct=100 * (r.median() - 1),
                area_within_30pct=100 * ((r > 0.7) & (r < 1.3)).mean())


rows = []
for name, d in [("all", df)] + list(df.groupby("seq")):
    for method in ["sweep", "vggt", "hybrid", "final"]:
        s = summary(d, method)
        if s:
            rows.append(dict(data=name, **s))
table = pd.DataFrame(rows)
print(table.round(2).to_markdown(index=False))

# area against both LiDAR definitions (2 cm and 1 cm below the road)
if "sam_area_m2" in df and "gt_area_1cm_m2" in df:
    print("\narea vs the two LiDAR definitions:")
    ar = []
    for col, lab in [("sam_area_m2", "SAM outline"), ("hybrid_area_m2", "hybrid (depth-based)")]:
        for ref, rl in [("gt_area_m2", "LiDAR >2 cm"), ("gt_area_1cm_m2", "LiDAR >1 cm")]:
            d = df.dropna(subset=[col, ref])
            d = d[(d[col] > 0) & (d[ref] > 0)]
            r_ = d[col] / d[ref]
            ar.append(dict(estimate=lab, reference=rl, n=len(d), median_ratio=r_.median(),
                           median_abs_err_pct=100 * (r_ - 1).abs().median(),
                           within_30pct=100 * ((r_ > 0.7) & (r_ < 1.3)).mean(),
                           corr=np.corrcoef(d[ref], d[col])[0, 1] if len(d) > 2 else np.nan))
    print(pd.DataFrame(ar).round(2).to_markdown(index=False))

# how sensitive is the hybrid to its switching threshold?
if {"sweep_valid", "vggt_area_m2", "sweep_area_m2"} <= set(df.columns):
    print("\nhybrid threshold check (sweep used when its matched fraction >= threshold, else VGGT):")
    th_rows = []
    for thr in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01]:
        d = df.copy()
        use = (d.sweep_valid >= thr) & d.sweep_area_m2.notna()
        fall = ~use & d.vggt_area_m2.isna()
        d["thr_area_m2"] = np.where(use | fall, d.sweep_area_m2, d.vggt_area_m2)
        d["thr_depth_m"] = np.where(use | fall, d.sweep_depth_m, d.vggt_depth_m)
        s_ = summary(d, "thr")
        th_rows.append(dict(threshold=thr, n_sweep=int(use.sum()), **{k: v for k, v in s_.items() if k != "method"}))
    print(pd.DataFrame(th_rows).round(2).to_markdown(index=False))

# does the confidence label separate good depths from bad ones?
if {"sweep_depth_m", "vggt_depth_m", "sweep_valid"} <= set(df.columns):
    def by_conf(agree):
        ch = [choose_row(r, 0.5, agree) for r in df.to_dict("records")]
        e = pd.Series([abs(c.depth_m - g) * 100 for c, g in zip(ch, df.gt_depth_m)])
        conf = pd.Series([c.confidence for c in ch])
        return e, conf

    e, conf = by_conf(2.0)
    print("\ndepth error by confidence label (agree within 2 cm):")
    print(pd.DataFrame([dict(confidence=k, n=int((conf == k).sum()), median_err_cm=e[conf == k].median(),
                             max_err_cm=e[conf == k].max()) for k in ["measured", "estimated", "low"]
                        if (conf == k).any()]).round(2).to_markdown(index=False))

    print("\nagreement check (confident sweep kept only if VGGT agrees within X cm):")
    ag = []
    for agree in [1.0, 1.5, 2.0, 2.5, 3.0, float("inf")]:
        e, conf = by_conf(agree)
        m = conf == "measured"
        ag.append(dict(agree_cm=agree, median_err_cm=e.median(), n_measured=int(m.sum()),
                       measured_median_cm=e[m].median(), measured_max_cm=e[m].max(),
                       over_2cm_overall=int((e > 2).sum())))
    print(pd.DataFrame(ag).round(2).to_markdown(index=False))

# depth read inside the mask vs inside the box (same sweep, same frames)
if {"sweep_depth_box_m", "sweep_depth_m", "sweep_n_mask"} <= set(df.columns):
    d = df[(df.sweep_n_mask > 0) & df.sweep_depth_box_m.notna()]
    if len(d):
        print("\nsweep depth: mask vs box (potholes where a mask was used):")
        mb = []
        for lab, sel in [("all", d.index == d.index), ("confident sweep", d.sweep_valid >= 0.5)]:
            dd = d[sel]
            mb.append(dict(potholes=lab, n=len(dd),
                           box_median_err_cm=(100 * (dd.sweep_depth_box_m - dd.gt_depth_m).abs()).median(),
                           mask_median_err_cm=(100 * (dd.sweep_depth_m - dd.gt_depth_m)).abs().median(),
                           box_bias_cm=(100 * (dd.sweep_depth_box_m - dd.gt_depth_m)).mean(),
                           mask_bias_cm=(100 * (dd.sweep_depth_m - dd.gt_depth_m)).mean()))
        print(pd.DataFrame(mb).round(2).to_markdown(index=False))
table.round(3).to_csv(out / "pothole_summary.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for method, mk in [("sweep", "o"), ("vggt", "x"), ("hybrid", "+"), ("final", "s")]:
    if f"{method}_area_m2" not in df:
        continue
    d = df.dropna(subset=[f"{method}_area_m2"])
    ax[0].scatter(d.gt_area_m2, d[f"{method}_area_m2"], marker=mk, label=method)
    ax[1].scatter(100 * d.gt_depth_m, 100 * d[f"{method}_depth_m"], marker=mk, label=method)
for k, (lab, unit) in enumerate([("area", "m²"), ("depth", "cm")]):
    lim = ax[k].get_xlim()[1] * 1.1
    ax[k].plot([0, lim], [0, lim], "k--", lw=1)
    ax[k].set_xlabel(f"LiDAR {lab} ({unit})")
    ax[k].set_ylabel(f"camera {lab} ({unit})")
    ax[k].legend()
fig.suptitle("per pothole, camera vs LiDAR")
fig.savefig(out / "potholes_camera_vs_lidar.png", dpi=150, bbox_inches="tight")
print(f"saved {out / 'potholes_camera_vs_lidar.png'}")
