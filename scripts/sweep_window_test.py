"""Does the plane sweep's matching window cause it to read deep potholes too shallow?

A 15 x 15 pixel window at 6-9 m covers ~7 cm across the road but ~25 cm along
it (the road is seen at a shallow angle), which averages the deepest part of a
pothole with its edges. This runs the sweep exactly as eval_potholes.py does
(same reference frames, neighbours, camera motion, masks) but scores several
window shapes in the same pass, so only the window differs.

python scripts/sweep_window_test.py germany_day2_7 germany_5_sw germany_13 ... --out results/sweep_window_test.csv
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
from pothole3d.geometry import measure_in_box, measure_in_mask
from pothole3d.masks import load_mask
from pothole3d.sweep import estimate_poses_robust, height_map_to_points, plane_sweep, roi_for_box
from pothole3d.tracks import label_box_near, lidar_potholes, project_pothole, select_refs

WINS = [15, 9, (15, 9), (15, 5), (21, 7)]                 # first = current setting
name = lambda w: f"{w}x{w}" if np.isscalar(w) else f"{w[0]}x{w[1]}"
ORIGINAL = {"germany_day2_7", "germany_5_sw"}

ap = argparse.ArgumentParser()
ap.add_argument("roads", nargs="+")
ap.add_argument("--root", default="data/card/germany_2days")
ap.add_argument("--masks", default="results/masks")
ap.add_argument("--hood-y", type=float, default=0.735)
ap.add_argument("--nb-targets", type=float, nargs="+", default=[-1.6, -1.0, -0.5, 0.5, 1.0])
ap.add_argument("--out", default="results/sweep_window_test.csv")
a = ap.parse_args()

rows = []
for road in a.roads:
    seq = CardSequence(Path(a.root) / road)
    K, H = seq.intr.K, seq.intr.height
    cal = json.loads((seq.root / "calib.json").read_text())
    cam_h, road_n = cal["cam_height"], np.array(cal["road_normal"])
    T_all = [seq.cam_to_world_ts(t) for t in seq.timestamps]
    pos = np.array([T[:3, 3] for T in T_all])
    for p in lidar_potholes(seq):
        t0 = time.time()
        per = {name(w): ([], []) for w in WINS}               # depths, valid fractions
        for i, pbox, rng in select_refs(seq, p, hood_y=a.hood_y):
            box = label_box_near(seq, i, pbox) or pbox
            d = (pos - pos[i]) @ T_all[i][:3, 2]
            nb, used = [], {i}
            for tg in a.nb_targets:
                for j in np.argsort(np.abs(d - tg)):
                    if abs(d[j] - tg) > 0.25:
                        break
                    bj, _ = project_pothole(seq, p, seq.timestamps[j])
                    if j in used or bj is None or bj[3] > (a.hood_y - 0.01) * H:
                        continue
                    nb.append(int(j))
                    used.add(j)
                    break
            if len(nb) < 2:
                continue
            mask = None
            for md in (Path(a.masks) / road, Path(a.masks) / road.replace("germany_", "")):
                mask = load_mask(md, seq.images[i].stem, p.pid, shape=(H, seq.intr.width))
                if mask is not None:
                    break
            ref, nbs = seq.image(i), [seq.image(j) for j in nb]
            poses = estimate_poses_robust(ref, nbs, K, road_n, [box], hood_y=a.hood_y)
            roi = roi_for_box(box, ref.shape, max_y=a.hood_y * H)
            res = plane_sweep(ref, nbs, poses, K, cam_h, roi, win=WINS, hood_y=a.hood_y, refine_box=box)
            if not isinstance(res, dict):
                continue
            for w in WINS:
                delta, score, n = res[w if np.isscalar(w) else tuple(w)]
                pts, pix = height_map_to_points(delta, roi, K, n, cam_h)
                m = measure_in_box(pts, pix, box)
                if mask is not None and mask.any():
                    mm = measure_in_mask(pts, pix, mask)
                    m = mm if mm.ok else m
                per[name(w)][1].append(float(np.isfinite(delta).mean()))
                if m.ok:
                    per[name(w)][0].append(m.max_depth_m)
        line = []
        for w in WINS:
            ds, vs = per[name(w)]
            dep = float(np.median(ds)) if ds else np.nan
            val = float(np.median(vs)) if vs else 0.0
            rows.append(dict(road=road, pid=p.pid, set="original" if road in ORIGINAL else "held-out",
                             gt_depth_m=p.gt_depth, window=name(w), depth_m=dep, valid=val, n_refs=len(ds)))
            line.append(f"{name(w)} {100 * dep:.1f}")
        print(f"{road} pothole {p.pid:2d}: LiDAR {100 * p.gt_depth:.1f} cm | " + " | ".join(line)
              + f"  [{time.time() - t0:.0f}s]", flush=True)

df = pd.DataFrame(rows)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(a.out, index=False)
df["err"] = 100 * (df.depth_m - df.gt_depth_m)

# fair comparison: the potholes the CURRENT window is confident on (same set for every window)
cur = df[(df.window == name(WINS[0])) & (df.valid >= 0.5) & df.depth_m.notna()].set_index(["road", "pid"]).index
fair = df.set_index(["road", "pid"]).loc[cur].reset_index()


def stats(g):
    e = g.err.dropna()
    slope = np.polyfit(100 * g.gt_depth_m[e.index], e, 1)[0] if len(e) > 2 else np.nan
    return pd.Series(dict(n=len(e), median_abs_err_cm=e.abs().median(), bias_cm=e.mean(),
                          over_1cm=int((e.abs() > 1).sum()), over_2cm=int((e.abs() > 2).sum()),
                          err_per_cm_of_depth=slope))


order = [name(w) for w in WINS]
print(f"\nPotholes where the current {name(WINS[0])} window is confident (matched >= 50%): {len(cur)}")
for label, part in [("all roads", fair), ("original roads", fair[fair.set == "original"]),
                    ("held-out roads", fair[fair.set == "held-out"])]:
    t = part.groupby("window").apply(stats).reindex(order)
    print(f"\n{label}:")
    print(t.round(2).to_markdown())
print("\n'err_per_cm_of_depth' near 0 = no depth-dependent bias; negative = deeper holes read shallower.")
conf = df[df.valid >= 0.5].groupby("window").size().reindex(order).rename("confident potholes (any)")
print(conf.to_markdown())
print(f"saved {a.out}")
