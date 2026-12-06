"""Road plane fitting and pothole measurement from 3D points.

Conventions: camera frame, X right, Y down, Z forward (OpenCV / CARD).
The camera sits at the origin, above the road.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np


@dataclass
class Plane:
    n: np.ndarray  # unit normal, oriented so the camera side is positive
    d: float       # plane: n.p + d = 0

    def signed_dist(self, pts: np.ndarray) -> np.ndarray:
        return pts @ self.n + self.d

    @property
    def camera_height(self) -> float:
        """Distance from the camera (origin) to the plane."""
        return float(self.d)


def fit_plane_ransac(pts: np.ndarray, thresh: float = 0.02, iters: int = 500,
                     seed: int = 0) -> tuple[Plane, np.ndarray]:
    """RANSAC plane fit followed by least-squares refit on inliers.

    thresh is in the units of pts. Returns the plane and the inlier mask.
    """
    if len(pts) < 3:
        raise ValueError("need at least 3 points to fit a plane")
    rng = np.random.default_rng(seed)
    best_inl, best_count = None, -1
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n /= norm
        d = -n @ s[0]
        inl = np.abs(pts @ n + d) < thresh
        c = int(inl.sum())
        if c > best_count:
            best_count, best_inl = c, inl
    p = pts[best_inl]
    c = p.mean(0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    n = vt[-1]
    d = -n @ c
    if d < 0:  # orient so the camera (origin) is on the positive side
        n, d = -n, -d
    plane = Plane(n=n, d=float(d))
    inl = np.abs(plane.signed_dist(pts)) < thresh
    return plane, inl


def plane_basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two orthonormal in-plane axes. u roughly follows camera X (lateral)."""
    u = np.array([1.0, 0.0, 0.0]) - n[0] * n
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v


@dataclass
class Measurement:
    area_m2: float
    length_m: float
    width_m: float
    max_depth_m: float      # 95th percentile depth below the road plane
    mean_depth_m: float
    volume_m3: float
    n_points: int
    camera_height_m: float
    range_m: float          # distance from camera to pothole centre
    ok: bool
    note: str = ""
    reliable: bool = False  # steep enough view and enough points to trust area

    # Area error is set by the viewing angle (camera height / range), not range
    # alone. Synthetic tests at 1.4 m height: area under by ~3% at 3 m, ~8% at
    # 4 m, ~14% at 5 m. 4.5 m at 1.4 m height = slope 0.31 (about 17 degrees),
    # which is ~5.8 m for a 1.81 m roof camera.
    MIN_VIEW_SLOPE = 1.4 / 4.5
    MIN_RELIABLE_POINTS = 150

    def to_dict(self) -> dict:
        return asdict(self)


def measure_pothole(pts_box: np.ndarray, pts_road: np.ndarray, *,
                    depth_thresh: float = 0.02, cell: float = 0.02,
                    bridge: float = 0.06, plane_thresh: float = 0.015,
                    return_debug: bool = False):
    """Measure a pothole in metric units.

    pts_box:  (N,3) points inside the pothole bounding box (metric)
    pts_road: (M,3) road points around the box, used for the local plane
    depth_thresh: a point counts as pothole if it lies this far below the road
    cell: footprint grid resolution in metres
    bridge: closing radius in metres, fills gaps between sparse points
    """
    empty = Measurement(0, 0, 0, 0, 0, 0, 0, 0, 0, False)
    if len(pts_road) < 50:
        empty.note = "too few road points for plane fit"
        return (empty, None) if return_debug else empty
    plane, _ = fit_plane_ransac(pts_road, thresh=plane_thresh)

    below = -plane.signed_dist(pts_box)  # positive = under the road surface
    sel = below > depth_thresh
    if sel.sum() < 10:
        m = empty
        m.camera_height_m = plane.camera_height
        m.note = "no points below road plane"
        return (m, None) if return_debug else m

    u, v = plane_basis(plane.n)
    P = pts_box[sel]
    # Footprint: intersect each viewing ray with the road plane. A ray that
    # lands below the road must have passed through the pothole opening, so
    # this recovers the opening even where the near rim hides the floor.
    t = -plane.d / (P @ plane.n)
    P_open = P * t[:, None]
    uv = np.stack([P_open @ u, P_open @ v], 1)
    lo = uv.min(0) - 2 * bridge
    ij = np.floor((uv - lo) / cell).astype(int)
    shape = tuple(ij.max(0) + int(np.ceil(2 * bridge / cell)) + 1)
    grid = np.zeros(shape, np.uint8)
    grid[ij[:, 0], ij[:, 1]] = 1

    # bridge sparse samples, keep the largest blob, fill interior holes
    k = max(1, int(round(bridge / cell)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    closed = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, ker)
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if nlab < 2:
        m = empty
        m.note = "no connected region"
        return (m, None) if return_debug else m
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    blob = (lab == best).astype(np.uint8)
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(blob)
    cv2.drawContours(filled, cnts, -1, 1, thickness=cv2.FILLED)

    area = float(filled.sum()) * cell * cell
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    length, width = max(w, h) * cell, min(w, h) * cell

    in_blob = filled[ij[:, 0], ij[:, 1]].astype(bool)
    dep = below[sel][in_blob]
    P_in = P[in_blob]
    # volume: per-cell max depth integrated over the footprint
    cell_depth = np.zeros(shape, np.float32)
    np.maximum.at(cell_depth, (ij[in_blob, 0], ij[in_blob, 1]), dep)
    volume = float(cell_depth.sum()) * cell * cell

    m = Measurement(
        area_m2=area, length_m=float(length), width_m=float(width),
        max_depth_m=float(np.percentile(dep, 95)), mean_depth_m=float(dep.mean()),
        volume_m3=volume, n_points=int(in_blob.sum()),
        camera_height_m=plane.camera_height,
        range_m=float(np.linalg.norm(P_in.mean(0))), ok=True)
    m.reliable = (m.camera_height_m / m.range_m >= Measurement.MIN_VIEW_SLOPE and
                  m.n_points >= Measurement.MIN_RELIABLE_POINTS)
    if return_debug:
        dbg = dict(plane=plane, sel_idx=np.flatnonzero(sel)[in_blob],
                   footprint=filled, cell=cell)
        return m, dbg
    return m


def split_box_and_ring(points: np.ndarray, pix: np.ndarray, box_xyxy, *,
                       ring: float = 1.0, max_range: float = 25.0):
    """Split points into those inside a pixel box and a road ring around it.

    points: (N,3); pix: (N,2) pixel coords of each point; box in pixels.
    ring: how far to grow the box (as a fraction of its size) for road points.
    """
    x0, y0, x1, y1 = box_xyxy
    bw, bh = x1 - x0, y1 - y0
    ok = np.isfinite(points).all(1) & (points[:, 2] > 0.3) & (points[:, 2] < max_range)
    inb = ok & (pix[:, 0] >= x0) & (pix[:, 0] < x1) & (pix[:, 1] >= y0) & (pix[:, 1] < y1)
    gx0, gx1 = x0 - ring * bw, x1 + ring * bw
    gy0, gy1 = y0 - ring * bh, y1 + ring * bh
    ing = ok & (pix[:, 0] >= gx0) & (pix[:, 0] < gx1) & (pix[:, 1] >= gy0) & (pix[:, 1] < gy1)
    return inb, ing & ~inb


def measure_in_box(points, pix, box_xyxy, **kw):
    """Convenience wrapper: points with pixel coords plus a box -> Measurement."""
    ring = kw.pop("ring", 1.0)
    return_debug = kw.pop("return_debug", False)
    inb, road = split_box_and_ring(points, pix, box_xyxy, ring=ring)
    out = measure_pothole(points[inb], points[road], return_debug=return_debug, **kw)
    if return_debug:
        m, dbg = out
        if dbg is not None:
            dbg["box_idx"] = np.flatnonzero(inb)
        return m, dbg
    return out


def split_by_mask(points: np.ndarray, pix: np.ndarray, mask: np.ndarray, *,
                  road_gap: float = 0.15, ring: float = 1.0, max_range: float = 25.0):
    """Split points into pothole (inside the mask) and road (a ring around it).

    mask: (H, W) bool, True = pothole, in the same pixel frame as pix.
    road_gap: road points must sit this far outside the mask edge (as a
        fraction of the mask size), so the rim does not tilt the road plane.
    ring: how far the road ring reaches (as a fraction of the mask size).
    """
    n = len(points)
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros(n, bool), np.zeros(n, bool)
    ok = np.isfinite(points).all(1) & (points[:, 2] > 0.3) & (points[:, 2] < max_range)
    u = np.clip(np.floor(pix[:, 0]).astype(int), 0, W - 1)
    v = np.clip(np.floor(pix[:, 1]).astype(int), 0, H - 1)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    bw, bh = x1 - x0, y1 - y0
    g = max(2, int(round(road_gap * max(bw, bh))))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1))
    near = cv2.dilate(mask.astype(np.uint8), ker) > 0
    inside = ok & mask[v, u]
    in_ring = ((pix[:, 0] >= x0 - ring * bw) & (pix[:, 0] < x1 + ring * bw) &
               (pix[:, 1] >= y0 - ring * bh) & (pix[:, 1] < y1 + ring * bh))
    road = ok & in_ring & ~near[v, u]
    return inside, road


def measure_in_mask(points, pix, mask, **kw):
    """Like measure_in_box, but the pothole is a pixel mask instead of a box."""
    gap = kw.pop("road_gap", 0.15)
    ring = kw.pop("ring", 1.0)
    inside, road = split_by_mask(points, pix, mask, road_gap=gap, ring=ring)
    return measure_pothole(points[inside], points[road], **kw)


def rescale_to_height(points: np.ndarray, plane_cam_height: float,
                      true_cam_height: float) -> np.ndarray:
    """Scale an up-to-scale reconstruction so the camera sits at its real height."""
    return points * (true_cam_height / plane_cam_height)
