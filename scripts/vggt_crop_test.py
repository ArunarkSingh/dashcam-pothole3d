"""Does a tighter crop (less shrinking before VGGT) fix VGGT reading potholes too shallow?

Runs only the VGGT branch, exactly as eval_potholes.py does (same reference
frame, same 12 distance-spaced frames, same scaling and measurement), once
per crop width, and compares each against LiDAR.

  crop 778 -> shrunk 1.5x to 518 px (current setting)
  crop 640 -> shrunk 1.24x
  crop 518 -> no shrinking (native resolution)

python scripts/vggt_crop_test.py germany_day2_7 germany_5_sw germany_13 ... --crops 778 640 518
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from pothole3d.card import CardSequence
from pothole3d.geometry import measure_in_box, measure_in_mask, split_box_and_ring
from pothole3d.masks import load_mask
from pothole3d.recon import make_crop, mask_to_net, reconstruct
from pothole3d.scale import metric_scale_from_height
from pothole3d.tracks import label_box_near, lidar_potholes, select_refs

ap = argparse.ArgumentParser()
ap.add_argument("roads", nargs="+")
ap.add_argument("--root", default="data/card/germany_2days")
ap.add_argument("--crops", type=int, nargs="+", default=[778, 640, 518])
ap.add_argument("--hood-y", type=float, default=0.735)
ap.add_argument("--targets", type=float, nargs="+",
                default=[-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.4, 0.8, 1.2, 1.6, 2.0])
ap.add_argument("--out", default="results/vggt_crop_test.csv")
ap.add_argument("--masks", default="results/masks",
                help="mask folders: <masks>/<road> or <masks>/<road without 'germany_'>; also measure VGGT inside the mask")
a = ap.parse_args()

rows = []
for road in a.roads:
    seq = CardSequence(Path(a.root) / road)
    K, W, H = seq.intr.K, seq.intr.width, seq.intr.height
    cam_h = json.loads((seq.root / "calib.json").read_text())["cam_height"]
    T_all = [seq.cam_to_world_ts(t) for t in seq.timestamps]
    pos = np.array([T[:3, 3] for T in T_all])
    for p in lidar_potholes(seq):
        refs = select_refs(seq, p, hood_y=a.hood_y)
        if not refs:
            continue
        i, pbox, rng = refs[0]
        box = label_box_near(seq, i, pbox) or pbox
        d = (pos - pos[i]) @ T_all[i][:3, 2]
        nb, used = [], {i}
        for tg in a.targets:
            for j in np.argsort(np.abs(d - tg)):
                if abs(d[j] - tg) > 0.25:
                    break
                if j not in used:
                    nb.append(int(j))
                    used.add(j)
                    break
        frames = [seq.image(i)] + [seq.image(j) for j in nb]
        mask = None
        for md in (Path(a.masks) / road, Path(a.masks) / road.replace("germany_", "")):
            mask = load_mask(md, seq.images[i].stem, p.pid, shape=(H, W))
            if mask is not None:
                break
        for cw in a.crops:
            t0 = time.time()
            row = dict(road=road, pid=p.pid, crop=cw, gt_depth_m=p.gt_depth, gt_area_m2=p.gt_area,
                       range_m=rng, n_frames=len(frames))
            try:
                crop = make_crop(box, W, H, cw, bottom_frac=a.hood_y)
                rec = reconstruct(frames, crop=crop, K_known=K)
                sx, sy = rec["scale_xy"]
                ox, oy = rec["offset_xy"]
                box_r = ((box[0] - ox) * sx, (box[1] - oy) * sy, (box[2] - ox) * sx, (box[3] - oy) * sy)
                Hr, Wr = rec["size"]
                inb, _ = split_box_and_ring(rec["points"], rec["pix"], box_r, ring=0.2)
                s, _ = metric_scale_from_height(rec["points"], rec["pix"], Hr, Wr, cam_h, exclude=inb)
                m = measure_in_box(rec["points"] * s, rec["pix"], box_r)
                if mask is not None and mask.any():
                    mm = measure_in_mask(rec["points"] * s, rec["pix"], mask_to_net(mask, rec))
                    row["vggt_mask_depth_m"] = mm.max_depth_m if mm.ok else np.nan
                row.update(ok=m.ok, vggt_depth_m=m.max_depth_m if m.ok else np.nan,
                           box_px=f"{box_r[2] - box_r[0]:.0f}x{box_r[3] - box_r[1]:.0f}", net=f"{Wr}x{Hr}")
            except Exception as e:                      # out of memory etc.
                row.update(ok=False, vggt_depth_m=np.nan, note=str(e)[:80])
            rows.append(row)
            vd = row["vggt_depth_m"]
            print(f"{road} pothole {p.pid:2d} crop {cw}: LiDAR {100 * p.gt_depth:.1f} cm | "
                  f"VGGT box {100 * vd:.1f} cm, mask {100 * row.get('vggt_mask_depth_m', np.nan):.1f} cm | pothole {row.get('box_px', '-')} px in a {row.get('net', '-')} input"
                  f"  [{time.time() - t0:.0f}s]", flush=True)

df = pd.DataFrame(rows)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(a.out, index=False)
df["err_cm"] = 100 * (df.vggt_depth_m - df.gt_depth_m)

# compare crops only on potholes every crop measured, so the sets match
key = ["road", "pid"]
ok_all = df.dropna(subset=["err_cm"]).groupby(key).crop.nunique() == len(a.crops)
common = ok_all[ok_all].index
dc = df.set_index(key).loc[common].reset_index()
print(f"\n{len(common)} potholes measured at every crop width (of {df.groupby(key).ngroups})")
summ = dc.groupby("crop").err_cm.agg(
    median_abs_err_cm=lambda e: e.abs().median(), bias_cm="mean",
    within_1cm_pct=lambda e: 100 * (e.abs() <= 1).mean(), over_2cm=lambda e: int((e.abs() > 2).sum()))
fails = df.groupby("crop").vggt_depth_m.apply(lambda v: int(v.isna().sum())).rename("failed")
print(summ.join(fails).round(2).sort_index(ascending=False).to_markdown())
if "vggt_mask_depth_m" in df:
    both = df.dropna(subset=["vggt_depth_m", "vggt_mask_depth_m"]).copy()
    both["box"] = 100 * (both.vggt_depth_m - both.gt_depth_m)
    both["mask"] = 100 * (both.vggt_mask_depth_m - both.gt_depth_m)
    both["surface"] = np.where(both.road == "germany_5_sw", "parking lot", "textured roads")
    print("\nVGGT depth read inside the box vs inside the mask (same reconstruction, same potholes):")
    t = both.groupby(["crop", "surface"]).agg(n=("box", "count"),
        box_median_err=("box", lambda e: e.abs().median()), mask_median_err=("mask", lambda e: e.abs().median()),
        box_bias=("box", "mean"), mask_bias=("mask", "mean"))
    print(t.round(2).to_markdown())
    f = df.groupby("crop")[["vggt_depth_m", "vggt_mask_depth_m"]].apply(lambda d: d.isna().sum())
    print("\nfailures (of", df.groupby("crop").size().iloc[0], "):")
    print(f.to_markdown())
print(f"saved {a.out}")
