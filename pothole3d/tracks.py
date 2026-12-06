"""Unique potholes across frames, and where each one appears in every frame.

A pothole is static, so once we know its LiDAR footprint in world
coordinates we can project it into any frame using the vehicle trajectory.
This is used only to decide which frames to measure from and to collect the
LiDAR reference; the camera-only measurement itself never uses LiDAR.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import measure_in_box


@dataclass
class Pothole:
    pid: int
    world_pts: np.ndarray           # LiDAR footprint (points below the road), world frame
    centre: np.ndarray              # world centre of the footprint
    gt: list = field(default_factory=list)   # LiDAR measurements (one per LiDAR frame)
    gt_1cm: list = field(default_factory=list)   # same, with a 1 cm depth threshold

    @property
    def gt_area(self):
        return float(np.median([m.area_m2 for m in self.gt]))

    @property
    def gt_area_1cm(self):
        v = [m.area_m2 for m in self.gt_1cm if m.ok]
        return float(np.median(v)) if v else float("nan")

    @property
    def gt_depth(self):
        return float(np.median([m.max_depth_m for m in self.gt]))


def lidar_potholes(seq, cls=0, min_points=150, min_depth=0.025, max_range=9.0, merge_dist=0.6):
    """Measure every labelled pothole with LiDAR and merge repeats of the same one."""
    found: list[Pothole] = []
    for i, ts in enumerate(seq.timestamps):
        if not seq._depth_path(ts).exists():
            continue
        boxes = seq.boxes(i, cls=cls)
        if not boxes:
            continue
        gt = seq.gt_points(i)
        pix = seq.project(gt)
        T = seq.cam_to_world(i)
        for _, box in boxes:
            m, dbg = measure_in_box(gt, pix, box, return_debug=True)
            if (not m.ok or dbg is None or m.n_points < min_points or m.max_depth_m < min_depth
                    or m.range_m > max_range):
                continue
            pts_cam = gt[dbg["box_idx"][dbg["sel_idx"]]]
            pts_w = pts_cam @ T[:3, :3].T + T[:3, 3]
            c = np.median(pts_w, 0)
            hit = next((p for p in found if np.linalg.norm(p.centre[:2] - c[:2]) < merge_dist), None)
            if hit is None:
                hit = Pothole(len(found), pts_w, c)
                found.append(hit)
            hit.gt.append(m)
            hit.gt_1cm.append(measure_in_box(gt, pix, box, depth_thresh=0.01))
    return found


def select_refs(seq, p, hood_y=0.735, hood_margin=0.04, min_range=5.0, max_range=9.0,
                max_refs=4, ref_spacing=0.7):
    """Reference frames for a pothole: 5-9 m ahead, clear of the hood, spread along the drive.

    Returns [(frame index, projected box, range)], mid-range views first.
    """
    H = seq.intr.height
    T_all = [seq.cam_to_world_ts(t) for t in seq.timestamps]
    pos = np.array([T[:3, 3] for T in T_all])
    cands = []
    for i, t in enumerate(seq.timestamps):
        box, rng = project_pothole(seq, p, t)
        if box is not None and box[3] <= (hood_y - hood_margin) * H and min_range <= rng <= max_range:
            cands.append((i, box, rng))
    cands.sort(key=lambda c: abs(c[2] - 6.5))
    refs = []
    for c in cands:
        if all(abs(float((pos[c[0]] - pos[r[0]]) @ T_all[r[0]][:3, 2])) >= ref_spacing for r in refs):
            refs.append(c)
        if len(refs) == max_refs:
            break
    return refs


def project_pothole(seq, p: Pothole, ts):
    """Pixel box of a pothole in the frame with timestamp ts, its range, or None."""
    T = np.linalg.inv(seq.cam_to_world_ts(ts))
    X = p.world_pts @ T[:3, :3].T + T[:3, 3]
    X = X[X[:, 2] > 0.5]
    if len(X) < 10:
        return None, None
    uv = seq.project(X)
    W, H = seq.intr.width, seq.intr.height
    x0, y0 = np.percentile(uv, 2, axis=0)
    x1, y1 = np.percentile(uv, 98, axis=0)
    if x0 < 0 or y0 < 0 or x1 >= W or y1 >= H:
        return None, None
    # the LiDAR footprint is the dip itself; pad like a human-drawn box
    pw, ph = 0.1 * (x1 - x0), 0.15 * (y1 - y0)
    c = T[:3, :3] @ p.centre + T[:3, 3]
    return (x0 - pw, y0 - ph, x1 + pw, y1 + ph), float(np.linalg.norm(c))


def label_box_near(seq, i, box, cls=0, min_iou=0.2):
    """Use the human label box in frame i that overlaps the projected box, if there is one."""
    best, best_iou = None, min_iou
    for _, b in seq.boxes(i, cls=cls):
        ix = max(0, min(box[2], b[2]) - max(box[0], b[0]))
        iy = max(0, min(box[3], b[3]) - max(box[1], b[1]))
        inter = ix * iy
        union = (box[2] - box[0]) * (box[3] - box[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        iou = inter / max(union, 1e-6)
        if iou > best_iou:
            best, best_iou = b, iou
    return best
