"""Per-pothole evaluation: multi-frame plane sweep (and optional VGGT) against LiDAR.

For each unique pothole:
  * reference frames: where it sits 5 to 9 m ahead and clear of the hood,
    up to --max-refs of them, at least 0.7 m apart along the drive
  * neighbours for each reference: chosen by distance travelled
    (about 0.5 to 1.6 m before and after), not by frame count
  * one plane-sweep measurement per reference, combined with a median
  * --vggt: one VGGT run with 12 frames spaced by distance, for comparison

The vehicle trajectory is used only to pick frames and to find the pothole
in each frame (a dashcam would use GPS speed and a detector for this).
Camera motion for the measurement is estimated from the images.

python scripts/eval_potholes.py data/card/germany_2days/germany_day2_7 --out results/day2_7_multi
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from pothole3d.card import CardSequence
from pothole3d.fusion import choose_row
from pothole3d.geometry import measure_in_box, measure_in_mask, split_box_and_ring
from pothole3d.masks import load_mask, save_mask
from pothole3d.sam_area import mask_area_on_plane
from pothole3d.sweep import estimate_poses_robust, height_map_to_points, plane_sweep, roi_for_box
from pothole3d.tracks import label_box_near, lidar_potholes, project_pothole

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--out", required=True)
ap.add_argument("--hood-y", type=float, default=0.735)
ap.add_argument("--hood-margin", type=float, default=0.04)
ap.add_argument("--min-range", type=float, default=5.0)
ap.add_argument("--max-range", type=float, default=9.0)
ap.add_argument("--max-refs", type=int, default=4)
ap.add_argument("--ref-spacing", type=float, default=0.7, help="metres between reference frames")
ap.add_argument("--nb-targets", type=float, nargs="+", default=[-1.6, -1.0, -0.5, 0.5, 1.0],
                help="neighbour offsets in metres along the drive (negative = earlier)")
ap.add_argument("--nb-tol", type=float, default=0.25)
def _win(v):
    """Matching window: '15' (square) or '15x5' (width x height in pixels)."""
    return tuple(int(x) for x in v.lower().split("x")) if "x" in v.lower() else int(v)


ap.add_argument("--win", type=_win, default=(15, 5),
                help="sweep matching window, e.g. 15x5 (default; wide and short = square on the road) or 15")
ap.add_argument("--vggt", action="store_true", help="also run VGGT with 12 distance-spaced frames")
ap.add_argument("--vggt-targets", type=float, nargs="+",
                default=[-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.4, 0.8, 1.2, 1.6, 2.0])
ap.add_argument("--vggt-crop", type=int, default=640,
                help="crop width fed to VGGT; 640 chosen on the 7-road crop test (778 before)")
ap.add_argument("--vggt-from", help="reuse VGGT results (by pothole id) from an earlier potholes.csv instead of rerunning")
ap.add_argument("--hybrid-thr", type=float, default=0.5,
                help="use the sweep when at least this fraction of its pixels matched confidently, otherwise VGGT")
ap.add_argument("--agree-cm", type=float, default=2.0,
                help="a confident sweep is kept only if VGGT agrees within this many cm")
ap.add_argument("--pids", type=int, nargs="+", help="only these pothole ids (for quick checks)")
ap.add_argument("--mask-dir", help="pothole masks, one PNG per pothole per frame (see pothole3d/masks.py); "
                                   "used for area and to split pothole from road for depth")
ap.add_argument("--make-masks", action="store_true",
                help="draw missing masks with SAM 2 from the box and save them to --mask-dir (needs the GPU)")
ap.add_argument("--sam-model", default="facebook/sam2.1-hiera-small")
ap.add_argument("--area-scale", type=float, default=0.68,
                help="mask area x this = area deeper than 2 cm (0.68 fits SAM 2 outlines; recheck for other masks)")
a = ap.parse_args()
if a.make_masks and not a.mask_dir:
    ap.error("--make-masks needs --mask-dir")
sam = None
if a.make_masks:
    from pothole3d.sam_area import SamOutliner
    sam = SamOutliner(a.sam_model)

seq = CardSequence(a.seq)
K = seq.intr.K
H_img = seq.intr.height
calib = json.loads((seq.root / "calib.json").read_text())
cam_h, road_n = calib["cam_height"], np.array(calib["road_normal"])
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

T_all = [seq.cam_to_world_ts(t) for t in seq.timestamps]
pos = np.array([T[:3, 3] for T in T_all])


def along(i, j):
    """Signed distance from frame i to frame j along frame i's forward direction (metres)."""
    return float((pos[j] - pos[i]) @ T_all[i][:3, 2])


def visible_box(p, j, strict_hood=True):
    box, rng = project_pothole(seq, p, seq.timestamps[j])
    if box is None:
        return None, None
    limit = (a.hood_y - (a.hood_margin if strict_hood else 0.01)) * H_img
    if box[3] > limit:
        return None, rng
    return box, rng


def pick_neighbours(i, p, targets, need_visible=True):
    used, out_idx = {i}, []
    d = np.array([along(i, j) for j in range(len(seq))])
    for tg in targets:
        cand = [j for j in np.argsort(np.abs(d - tg)) if abs(d[j] - tg) <= a.nb_tol and j not in used]
        for j in cand:
            if need_visible and visible_box(p, j, strict_hood=False)[0] is None:
                continue
            out_idx.append(int(j))
            used.add(j)
            break
    return out_idx


def sweep_measure(i, box, nb_idx, mask=None):
    """Plane sweep around one box. Returns (measurement, box-only measurement, valid, valid_box, poses ok).

    With a mask, depth is read inside the mask and the road plane is fitted
    clear of it; the box-only measurement is kept for comparison.
    """
    ref = seq.image(i)
    nbs = [seq.image(j) for j in nb_idx]
    poses = estimate_poses_robust(ref, nbs, K, road_n, [box], hood_y=a.hood_y)
    roi = roi_for_box(box, ref.shape, max_y=a.hood_y * H_img)
    delta, score, n = plane_sweep(ref, nbs, poses, K, cam_h, roi, win=a.win, hood_y=a.hood_y, refine_box=box)
    n_ok = sum(q is not None for q in poses)
    if delta is None:
        return None, None, 0.0, 0.0, n_ok
    pts, pix = height_map_to_points(delta, roi, K, n, cam_h)
    bx0, by0 = int(box[0] - roi[0]), int(box[1] - roi[1])
    bx1, by1 = int(box[2] - roi[0]), int(box[3] - roi[1])
    in_box = np.isfinite(delta[max(0, by0):by1, max(0, bx0):bx1])
    valid_box = float(in_box.mean()) if in_box.size else 0.0
    m_box = measure_in_box(pts, pix, box)
    m = m_box
    if mask is not None and mask.any():
        m_mask = measure_in_mask(pts, pix, mask)
        if m_mask.ok:
            m_mask.note = "mask"
            m = m_mask
    return m, m_box, float(np.isfinite(delta).mean()), valid_box, n_ok


def get_mask(i, box, pid):
    """Mask for pothole pid in frame i: from --mask-dir, else drawn by SAM 2 if --make-masks, else None."""
    if not a.mask_dir:
        return None, ""
    stem = seq.images[i].stem
    m = load_mask(a.mask_dir, stem, pid, shape=(seq.intr.height, seq.intr.width))
    if m is not None:
        return m, "file"
    if sam is not None:
        m, _ = sam.outline(seq.image(i), box)
        save_mask(a.mask_dir, stem, pid, m)
        return m, "sam"
    return None, ""


def vggt_measure(i, box, nb_idx, mask=None):
    from pothole3d.recon import make_crop, mask_to_net, reconstruct
    from pothole3d.scale import metric_scale_from_height
    frames = [seq.image(i)] + [seq.image(j) for j in nb_idx]
    Hi, Wi = frames[0].shape[:2]
    crop = make_crop(box, Wi, Hi, a.vggt_crop, bottom_frac=a.hood_y)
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
        if mm.ok:
            mm.note = "mask"
            return mm
    return m


prev_vggt = None
if a.vggt_from:
    prev_vggt = pd.read_csv(a.vggt_from).set_index("pid")
potholes = lidar_potholes(seq)
print(f"{len(potholes)} unique LiDAR-confirmed potholes "
      f"(from {sum(len(p.gt) for p in potholes)} LiDAR measurements)")
rows = []
for p in potholes:
    if a.pids and p.pid not in a.pids:
        continue
    t0 = time.time()
    # candidate reference frames: pothole 5-9 m ahead, clear of the hood
    cands = []
    for i in range(len(seq)):
        box, rng = visible_box(p, i)
        if box is not None and a.min_range <= rng <= a.max_range:
            cands.append((i, box, rng))
    # prefer mid-range views, keep references apart along the drive
    cands.sort(key=lambda c: abs(c[2] - 6.5))
    refs = []
    for i, box, rng in cands:
        if all(abs(along(i, r[0])) >= a.ref_spacing for r in refs):
            refs.append((i, box, rng))
        if len(refs) == a.max_refs:
            break

    meas, meas_all, box_depths, mask_areas, mask_src = [], [], [], [], []
    for i, pbox, rng in refs:
        box = label_box_near(seq, i, pbox) or pbox
        mask, src = get_mask(i, box, p.pid)
        if mask is not None and mask.any():
            area, _ = mask_area_on_plane(mask, K, road_n, cam_h)
            if np.isfinite(area) and area > 0:
                mask_areas.append(area)
                mask_src.append(src)
        nb = pick_neighbours(i, p, a.nb_targets)
        if len(nb) < 2:
            continue
        m, m_box, valid, valid_box, n_ok = sweep_measure(i, box, nb, mask)
        if m is not None:
            meas_all.append((valid, valid_box))
        if m_box is not None and m_box.ok:
            box_depths.append(m_box.max_depth_m)
        if m is not None and m.ok:
            meas.append((m, valid, rng, len(nb), n_ok))
    row = dict(pid=p.pid, n_lidar=len(p.gt), gt_area_m2=p.gt_area, gt_depth_m=p.gt_depth,
               gt_range_m=float(np.median([g.range_m for g in p.gt])),
               n_ref_candidates=len(cands), n_refs=len(refs), n_refs_ok=len(meas),
               sweep_valid=float(np.median([v for v, _ in meas_all])) if meas_all else 0.0,
               sweep_valid_box=float(np.median([vb for _, vb in meas_all])) if meas_all else 0.0)
    if meas:
        row.update(sweep_area_m2=float(np.median([m.area_m2 for m, *_ in meas])),
                   sweep_depth_m=float(np.median([m.max_depth_m for m, *_ in meas])),
                   sweep_areas=";".join(f"{m.area_m2:.3f}" for m, *_ in meas),
                   sweep_depths=";".join(f"{m.max_depth_m:.3f}" for m, *_ in meas),
                   sweep_ranges=";".join(f"{r:.1f}" for _, _, r, _, _ in meas),
                   sweep_n_mask=sum(m.note == "mask" for m, *_ in meas))
    if box_depths:
        row["sweep_depth_box_m"] = float(np.median(box_depths))
    if mask_areas:
        row.update(mask_area_m2=float(np.median(mask_areas)), mask_n=len(mask_areas),
                   mask_areas=";".join(f"{v:.3f}" for v in mask_areas),
                   mask_source=";".join(sorted(set(mask_src))))
    if prev_vggt is not None and p.pid in prev_vggt.index:
        pv = prev_vggt.loc[p.pid]
        row.update({k: pv[k] for k in ("vggt_area_m2", "vggt_depth_m", "vggt_frames") if k in pv and pd.notna(pv[k])})
    elif a.vggt and refs:
        i, pbox, rng = refs[0]
        box = label_box_near(seq, i, pbox) or pbox
        nb = pick_neighbours(i, p, a.vggt_targets, need_visible=False)
        try:
            mv = vggt_measure(i, box, nb, get_mask(i, box, p.pid)[0])
            row.update(vggt_area_m2=mv.area_m2 if mv.ok else np.nan,
                       vggt_depth_m=mv.max_depth_m if mv.ok else np.nan, vggt_frames=1 + len(nb))
        except Exception as e:                       # out of memory etc.
            row.update(vggt_note=str(e)[:80])
    # hybrid: confident sweep cross-checked against VGGT, else VGGT, else a low-confidence sweep
    c = choose_row(row, a.hybrid_thr, a.agree_cm)
    row.update(hybrid_area_m2=c.area_m2, hybrid_depth_m=c.depth_m, hybrid_method=c.method,
               hybrid_confidence=c.confidence, hybrid_reason=c.reason)
    # final answer: depth from the hybrid, area from the mask (else the hybrid's depth-based area)
    row.update(final_depth_m=c.depth_m, final_confidence=c.confidence,
               final_area_m2=a.area_scale * row["mask_area_m2"] if "mask_area_m2" in row else c.area_m2)
    rows.append(row)
    sa, sd = row.get("sweep_area_m2"), row.get("sweep_depth_m")
    print(f"pothole {p.pid:2d}: LiDAR {p.gt_area:.3f} m2 {p.gt_depth * 100:.1f} cm | "
          f"refs {len(meas)}/{len(refs)} (of {len(cands)} candidates) | "
          + (f"sweep {sa:.3f} m2 {sd * 100:.1f} cm" if sa is not None else "sweep -")
          + (f" | vggt {row.get('vggt_area_m2', np.nan):.3f} m2 {row.get('vggt_depth_m', np.nan) * 100:.1f} cm"
             if a.vggt else "")
          + (f" | mask {row['mask_area_m2']:.3f} m2 x{a.area_scale}" if "mask_area_m2" in row else "")
          + f" | sweep matched {100 * row['sweep_valid']:.0f}% -> {row.get('hybrid_method', '-')} ({row.get('hybrid_confidence', '-')})"
          + f"  [{time.time() - t0:.0f}s]", flush=True)

keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "pid", k))
with open(out / "potholes.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print(f"wrote {out / 'potholes.csv'}")
