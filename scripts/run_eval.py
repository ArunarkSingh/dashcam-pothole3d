"""Measure every labelled pothole with LiDAR (reference) and camera-only (VGGT).

python scripts/run_eval.py /path/to/sequence --cls <pothole_class_id> \
    --cam-height 1.52 --mono --out results/seq01

Without --mono it only runs the LiDAR reference (works on CPU, good for a first check).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from pothole3d.card import CardSequence
from pothole3d.geometry import measure_in_box, split_box_and_ring
from pothole3d.scale import metric_scale_from_height
from pothole3d.viz import overlay, footprint_png

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--cls", type=int, required=True)
ap.add_argument("--cam-height", type=float, help="metres; required for --mono")
ap.add_argument("--mono", action="store_true", help="also measure with a camera-only method")
ap.add_argument("--method", choices=["vggt", "sweep"], default="vggt",
                help="camera-only method: vggt (learned multi-view) or sweep (road plane sweep, CPU)")
ap.add_argument("--max-range", type=float, default=8.0, help="skip boxes farther than this (LiDAR range)")
ap.add_argument("--before", type=int, default=3)
ap.add_argument("--after", type=int, default=3)
ap.add_argument("--crop-width", type=int, default=0,
                help="crop a window this many pixels wide on the road ahead before VGGT (0 = full frame)")
ap.add_argument("--known-k", action="store_true",
                help="unproject with the calibrated camera instead of VGGT's focal-length guess")
ap.add_argument("--hood-y", type=float, default=0.72,
                help="ignore image rows below this fraction of height (car hood)")
ap.add_argument("--win", type=int, default=15, help="sweep: matching window in pixels")
ap.add_argument("--hood-margin", type=float, default=0.04,
                help="sweep: skip boxes whose bottom is within this fraction of the hood line")
ap.add_argument("--viz", type=int, default=20, help="save overlays for the first N measurements")
ap.add_argument("--out", default="results")
a = ap.parse_args()
if a.mono and a.method == "vggt" and a.cam_height is None:
    ap.error("--mono needs --cam-height (run calibrate_height.py)")

out = Path(a.out)
(out / "viz").mkdir(parents=True, exist_ok=True)
seq = CardSequence(a.seq)
rows, nviz = [], 0

for i in range(len(seq)):
    boxes = seq.boxes(i, cls=a.cls)
    if not boxes:
        continue
    gt = seq.gt_points(i)
    if gt is None:
        continue
    pix_gt = seq.project(gt)
    rec = None
    img = None
    for b, (_, box) in enumerate(boxes):
        m_gt, dbg_gt = measure_in_box(gt, pix_gt, box, return_debug=True)
        if not m_gt.ok or m_gt.range_m > a.max_range:
            continue
        row = dict(frame=i, ts=seq.timestamps[i], box=b,
                   **{f"gt_{k}": v for k, v in m_gt.to_dict().items()})
        if a.mono:
            if rec is None and a.method == "sweep":
                from pothole3d.recon import neighbour_indices
                from pothole3d.sweep import estimate_poses_robust
                calib_path = seq.root / "calib.json"
                if not calib_path.exists():
                    sys.exit(f"{calib_path} missing: run scripts/calibrate_height.py on this sequence first")
                calib = json.loads(calib_path.read_text())
                road_n = np.array(calib["road_normal"])
                idx = neighbour_indices(i, seq.timestamps, a.before, a.after)
                ref_img = seq.image(i)
                nb_imgs = [seq.image(j) for j in idx[1:]]
                poses = estimate_poses_robust(ref_img, nb_imgs, seq.intr.K, road_n,
                                              [b for _, b in boxes], hood_y=a.hood_y)
                rec = dict(n_frames=1 + sum(p is not None for p in poses), poses=poses,
                           ref=ref_img, nbs=nb_imgs, cam_height=calib["cam_height"])
            if rec is None:
                from pothole3d.recon import reconstruct, neighbour_indices, make_crop
                idx = neighbour_indices(i, seq.timestamps, a.before, a.after)
                frames = [seq.image(j) for j in idx]
                if a.crop_width:
                    cx = np.mean([0.5 * (b[0] + b[2]) for _, b in boxes])
                    Hi, Wi = frames[0].shape[:2]
                    crop = make_crop((cx, 0, cx, 0), Wi, Hi, a.crop_width, bottom_frac=a.hood_y)
                    rec = reconstruct(frames, crop=crop, K_known=seq.intr.K if a.known_k else None)
                else:
                    rec = reconstruct(frames, K_known=seq.intr.K if a.known_k else None)
                    rec["points"][rec["pix"][:, 1] > a.hood_y * rec["size"][0]] = np.nan
                rec["n_frames"] = len(idx)
            if a.method == "sweep":
                from pothole3d.sweep import plane_sweep, height_map_to_points, roi_for_box
                Himg = rec["ref"].shape[0]
                roi = roi_for_box(box, rec["ref"].shape, max_y=a.hood_y * Himg)
                too_close = box[3] > (a.hood_y - a.hood_margin) * Himg
                delta = None
                if not too_close:
                    delta, score, n = plane_sweep(rec["ref"], rec["nbs"], rec["poses"], seq.intr.K,
                                                  rec["cam_height"], roi, win=a.win, hood_y=a.hood_y,
                                                  refine_box=box)
                if delta is None:
                    pts_m = np.full((1, 3), np.nan)
                    sweep_pix = np.zeros((1, 2))
                else:
                    pts_m, sweep_pix = height_map_to_points(delta, roi, seq.intr.K, n, rec["cam_height"])
                box_r = box
                rec["points"], rec["pix"], rec["scale_xy"], rec["offset_xy"] = pts_m, sweep_pix, (1.0, 1.0), (0, 0)
                m_mo, dbg_mo = measure_in_box(pts_m, sweep_pix, box_r, return_debug=True)
                if too_close:
                    m_mo.note = "too close to hood for sweep"
            else:
                sx, sy = rec["scale_xy"]
                ox, oy = rec.get("offset_xy", (0, 0))
                box_r = ((box[0] - ox) * sx, (box[1] - oy) * sy, (box[2] - ox) * sx, (box[3] - oy) * sy)
                H, W = rec["size"]
                inb, _ = split_box_and_ring(rec["points"], rec["pix"], box_r, ring=0.2)
                s, _ = metric_scale_from_height(rec["points"], rec["pix"], H, W, a.cam_height, exclude=inb)
                pts_m = rec["points"] * s
                m_mo, dbg_mo = measure_in_box(pts_m, rec["pix"], box_r, return_debug=True)
            row.update({f"mono_{k}": v for k, v in m_mo.to_dict().items()})
            row["mono_n_frames"] = rec["n_frames"]
            if a.method == "vggt":
                row["mono_fx_pred"] = float(rec["K_pred"][0, 0])
                row["mono_fx_used"] = float(rec["K_used"][0, 0])
        rows.append(row)

        if nviz < a.viz:
            img = img if img is not None else seq.image(i)
            cv2.imwrite(str(out / "viz" / f"f{i:05d}_b{b}_lidar.jpg"),
                        overlay(img, pix_gt, gt, dbg_gt, m_gt, box, "LiDAR reference"))
            if dbg_gt is not None:
                footprint_png(dbg_gt, out / "viz" / f"f{i:05d}_b{b}_lidar_top.png")
            if a.mono:
                cv2.imwrite(str(out / "viz" / f"f{i:05d}_b{b}_camera.jpg"),
                            overlay(img, rec["pix"], pts_m, dbg_mo, m_mo, box_r,
                                    f"camera only ({a.method})", scale_xy=rec["scale_xy"],
                                    offset_xy=rec.get("offset_xy", (0, 0))))
            nviz += 1
    print(f"frame {i}: {len(boxes)} boxes, {len(rows)} measurements so far", flush=True)

if rows:
    with open(out / "measurements.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
(out / "args.json").write_text(json.dumps(vars(a), indent=2))
print(f"wrote {len(rows)} rows to {out / 'measurements.csv'}")
