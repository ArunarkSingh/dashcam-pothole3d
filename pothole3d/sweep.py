"""Road-surface plane sweep: full-resolution pothole height maps from video.

Idea: a flat road seen from two camera positions is related by a homography.
A surface sitting delta metres below the road is related by a slightly
different homography. For every pixel near the pothole we try a range of
deltas, warp the neighbouring frames onto the reference frame with each one,
and keep the delta where the frames agree best. That gives the height of the
surface relative to the road at each pixel, at full image resolution.

Only the calibrated intrinsics K and the camera height are needed. Camera
motion and the road plane are estimated from the images themselves.

Conventions: camera frame X right, Y down, Z forward. The road plane in the
reference camera is n.X = d, with n pointing from the camera towards the road
(roughly +Y) and d the camera height. A pixel's surface height relative to
the road is delta: positive = below the road (a dip).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class RelPose:
    R: np.ndarray       # rotation reference -> neighbour
    t_d: np.ndarray     # translation reference -> neighbour, divided by camera height
    n: np.ndarray       # road normal in the reference camera
    inliers: int
    H: np.ndarray       # pixel homography of the road, reference -> neighbour


def _gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def road_mask(shape, boxes=(), y_range=(0.45, 0.72), x_range=(0.15, 0.85), pad=1.0):
    """Region likely to be road, with the pothole boxes (and a margin) removed."""
    H, W = shape[:2]
    m = np.zeros((H, W), np.uint8)
    m[int(y_range[0] * H):int(y_range[1] * H), int(x_range[0] * W):int(x_range[1] * W)] = 255
    for (x0, y0, x1, y1) in boxes:
        bw, bh = x1 - x0, y1 - y0
        cv2.rectangle(m, (int(x0 - pad * bw), int(y0 - pad * bh)),
                      (int(x1 + pad * bw), int(y1 + pad * bh)), 0, -1)
    return m


_SIFT = None


def _sift():
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.01)
    return _SIFT


class _KP:
    """Minimal keypoint stand-in (only .pt is used downstream)."""
    __slots__ = ("pt",)

    def __init__(self, pt):
        self.pt = pt


def _detect(g, mask=None):
    """SIFT keypoints and descriptors inside mask.

    OpenCV keeps the strongest `nfeatures` points over the whole image before
    it applies the mask, so on a forested road the cap was used up by tree
    branches above the road and almost nothing was left inside the mask.
    Cropping to the mask's bounding box first avoids that.
    """
    if mask is None:
        return _sift().detectAndCompute(g, None)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [], None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    k, d = _sift().detectAndCompute(np.ascontiguousarray(g[y0:y1, x0:x1]),
                                    np.ascontiguousarray(mask[y0:y1, x0:x1]))
    return [_KP((kp.pt[0] + x0, kp.pt[1] + y0)) for kp in k], d


def road_homography(ref, nb, mask, ransac_px=1.5, min_inliers=40):
    """Homography of the road plane between two frames, from SIFT matches."""
    g0, g1 = _gray(ref), _gray(nb)
    # legacy path (first prototype, not used by eval_potholes.py); keeps whole-image detection
    k0, d0 = _sift().detectAndCompute(g0, mask)
    k1, d1 = _sift().detectAndCompute(g1, mask)
    if d0 is None or d1 is None or len(k0) < min_inliers or len(k1) < min_inliers:
        return None, 0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d0, d1, k=2)
    good = [m for m, n2 in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n2.distance]
    if len(good) < min_inliers:
        return None, 0
    p0 = np.float32([k0[m.queryIdx].pt for m in good])
    p1 = np.float32([k1[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(p0, p1, cv2.RANSAC, ransac_px, maxIters=5000, confidence=0.999)
    if H is None:
        return None, 0
    return H, int(inl.sum())


def decompose_road(H, K, expected_n=None):
    """Split a road homography into rotation, translation/height and road normal.

    OpenCV returns up to 4 solutions. The road normal must point down from the
    camera (+Y) and agree with the expected normal (from previous frames or a
    level camera) as closely as possible.
    """
    n_sol, Rs, ts, ns = cv2.decomposeHomographyMat(H, K)
    expected_n = np.array([0.0, 1.0, 0.0]) if expected_n is None else expected_n
    best, best_score = None, -np.inf
    for R, t, n in zip(Rs, ts, ns):
        n = n.ravel()
        t = t.ravel()
        if n @ expected_n < 0:  # flip sign pair so the normal points at the road
            n, t = -n, -t
        score = n @ expected_n
        if score > best_score:
            best, best_score = (R, t, n), score
    R, t, n = best
    return R, t, n / np.linalg.norm(n)


def estimate_poses(ref, nbs, boxes, K, mask=None):
    """Relative pose of each neighbour frame, using the road as a reference plane.

    Returns a list (None where matching failed) and the median road normal.
    """
    mask = road_mask(ref.shape, boxes) if mask is None else mask
    out, normals = [], []
    for nb in nbs:
        H, ninl = road_homography(ref, nb, mask)
        if H is None:
            out.append(None)
            continue
        R, t_d, n = decompose_road(H, K)
        out.append(RelPose(R, t_d, n, ninl, H))
        normals.append(n)
    n_med = None
    if normals:
        n_med = np.median(np.stack(normals), 0)
        n_med /= np.linalg.norm(n_med)
        # re-pick each decomposition consistently with the shared normal
        for i, p in enumerate(out):
            if p is not None:
                R, t_d, n = decompose_road(p.H, K, expected_n=n_med)
                out[i] = RelPose(R, t_d, n, p.inliers, p.H)
    return out, n_med


def _zncc_maps(a, b, win):
    """Windowed zero-mean normalised cross-correlation, per pixel.

    win: odd int (square window) or (width, height) in pixels. A wide, short
    window covers a roughly square patch of road at a shallow viewing angle.
    """
    k = (win, win) if np.isscalar(win) else (int(win[0]), int(win[1]))
    ma, mb = cv2.blur(a, k), cv2.blur(b, k)
    va = cv2.blur(a * a, k) - ma * ma
    vb = cv2.blur(b * b, k) - mb * mb
    cov = cv2.blur(a * b, k) - ma * mb
    return cov / np.sqrt(np.maximum(va * vb, 1e-6))


def refine_road_alignment(ref, nb, H_init, box, hood_y=None, grow=3.0, iters=200):
    """Dense ECC alignment of the road around a pothole.

    H_init: pixel homography reference -> neighbour (full image coordinates).
    Aligns a window of road around the box (the box itself excluded), so the
    local road surface lines up to a fraction of a pixel. Returns the refined
    full-image homography, or None if ECC fails.
    """
    Hh, Ww = ref.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    gx, gy = grow * bw, max(grow * bh, 0.8 * bw)
    ax0, ay0 = int(max(0, x0 - gx)), int(max(0, y0 - gy))
    ax1 = int(min(Ww, x1 + gx))
    ay1 = int(min(Hh if hood_y is None else hood_y * Hh, y1 + gy))
    tmpl = _gray(ref)[ay0:ay1, ax0:ax1].astype(np.float32)
    mask = np.full(tmpl.shape, 255, np.uint8)
    pad = 0.3
    mask[max(0, int(y0 - pad * bh - ay0)):int(y1 + pad * bh - ay0),
         max(0, int(x0 - pad * bw - ax0)):int(x1 + pad * bw - ax0)] = 0
    g = _gray(nb).astype(np.float32)
    in_mask = np.full(g.shape, 255, np.uint8)
    if hood_y is not None:
        in_mask[int(hood_y * Hh):] = 0
    T = np.array([[1, 0, ax0], [0, 1, ay0], [0, 0, 1.0]])
    W0 = (H_init @ T).astype(np.float32)
    W0 /= W0[2, 2]
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-6)
    try:
        if hasattr(cv2, "findTransformECCWithMask"):          # OpenCV >= 4.12
            _, W = cv2.findTransformECCWithMask(tmpl, g, mask, in_mask, W0, cv2.MOTION_HOMOGRAPHY, crit, 5)
        else:                                                # older: blank the pothole in the template
            tmpl = np.where(mask > 0, tmpl, cv2.blur(tmpl, (51, 51)))
            _, W = cv2.findTransformECC(tmpl, g, W0, cv2.MOTION_HOMOGRAPHY, crit, None, 5)
    except cv2.error:
        return None
    # reject alignments that wandered far from the starting guess
    corners = np.array([[0, 0, 1], [tmpl.shape[1], 0, 1], [0, tmpl.shape[0], 1], [tmpl.shape[1], tmpl.shape[0], 1]], float).T
    a_, b_ = W0.astype(np.float64) @ corners, W.astype(np.float64) @ corners
    if np.max(np.abs(a_[:2] / a_[2] - b_[:2] / b_[2])) > 25:
        return None
    return W.astype(np.float64) @ np.linalg.inv(T)


def plane_sweep(ref, nbs, poses, K, cam_height, roi, deltas=None, win=9, min_views=2,
                hood_y=None, min_valid_views=1, refine_box=None):
    """Height-below-road map inside roi = (x0, y0, x1, y1) of the reference frame.

    hood_y: image rows below this fraction of the height show the car's hood.
      They are ignored in every frame, so road that has gone under the hood in
      a later frame cannot be matched against the hood.
    Each pixel's score is the mean over the neighbour frames that actually see
    it; pixels seen by fewer than min_valid_views neighbours are left empty.
    refine_box: if given (the pothole box), the road around it is aligned
      densely with ECC and the camera motion is used only for the parallax
      of surfaces off the road plane.
    Returns delta (metres, + = below road, NaN where unreliable), the matching
    score, and the shared road normal used.
    """
    deltas = np.arange(-0.03, 0.10 + 1e-9, 0.0025) if deltas is None else deltas
    x0, y0, x1, y1 = [int(round(v)) for v in roi]
    w, h = x1 - x0, y1 - y0
    T = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.0]])
    Kinv = np.linalg.inv(K)
    a = _gray(ref)[y0:y1, x0:x1].astype(np.float32)

    used = [(nb, p) for nb, p in zip(nbs, poses) if p is not None]
    if len(used) < min_views:
        return None, None, None
    n = np.median(np.stack([p.n for _, p in used]), 0)
    n /= np.linalg.norm(n)

    multi = isinstance(win, list)
    wins = win if multi else [win]
    costs = [np.zeros((len(deltas), h, w), np.float32) for _ in wins]
    counts = [np.zeros((len(deltas), h, w), np.float32) for _ in wins]
    for nb, p in used:
        g = _gray(nb).astype(np.float32)
        if hood_y is not None:
            g[int(hood_y * g.shape[0]):] = np.nan
        H0 = None
        if refine_box is not None:
            H_pose = K @ (p.R + np.outer(p.t_d, n)) @ Kinv
            H0 = refine_road_alignment(ref, nb, H_pose, refine_box, hood_y=hood_y)
            if H0 is not None:
                lam = np.sum(H0 * H_pose) / np.sum(H0 * H0)     # match the pose homography's scale
                H0 = lam * H0
        P = K @ np.outer(p.t_d, n) @ Kinv                        # parallax direction of off-plane surfaces
        for k, dl in enumerate(deltas):
            s = cam_height / (cam_height + dl)       # plane n.X = d + delta
            if H0 is not None:
                M = (H0 + (s - 1) * P) @ T
            else:
                Hn = p.R + s * np.outer(p.t_d, n)    # normalised homography ref -> nb
                M = K @ Hn @ Kinv @ T                # roi pixel -> neighbour pixel
            warped = cv2.warpPerspective(g, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
            for c_, n_, w_ in zip(costs, counts, wins):
                z = _zncc_maps(a, warped, w_)
                ok = np.isfinite(z)
                c_[k][ok] += z[ok]
                n_[k][ok] += 1
    out = {}
    for c_, n_, w_ in zip(costs, counts, wins):
        seen = n_.min(0)                     # views that saw this pixel at every delta
        out[w_ if np.isscalar(w_) else tuple(w_)] = _pick_heights(c_, n_, seen, deltas, min_valid_views,
                                                                   hood_y, y0, y1, ref.shape[0]) + (n,)
    return out if multi else out[wins[0] if np.isscalar(wins[0]) else tuple(wins[0])]


def _pick_heights(cost, count, seen, deltas, min_valid_views, hood_y, y0, y1, img_h):
    """Best height per pixel from the cost volume, with sub-step refinement and validity checks."""
    cost = np.where(count > 0, cost / np.maximum(count, 1), -1.0)

    best = np.argmax(cost, 0)
    score = np.take_along_axis(cost, best[None], 0)[0]
    # sub-step refinement with a parabola through the best score and its neighbours
    kk = np.clip(best, 1, len(deltas) - 2)
    c0 = np.take_along_axis(cost, (kk - 1)[None], 0)[0]
    c1 = np.take_along_axis(cost, kk[None], 0)[0]
    c2 = np.take_along_axis(cost, (kk + 1)[None], 0)[0]
    den = c0 - 2 * c1 + c2
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(np.abs(den) > 1e-6, 0.5 * (c0 - c2) / den, 0.0)
    step = deltas[1] - deltas[0]
    delta = deltas[kk] + np.clip(off, -1, 1) * step
    bad = (score < 0.5) | (best == 0) | (best == len(deltas) - 1) | (seen < min_valid_views)
    if hood_y is not None:
        rows = np.arange(y0, y1)[:, None] >= hood_y * img_h
        bad |= np.broadcast_to(rows, bad.shape)
    delta = np.where(bad, np.nan, delta)
    return delta, score


def height_map_to_points(delta, roi, K, n, cam_height):
    """3D points (camera frame) for each roi pixel lying on the plane n.X = d + delta."""
    x0, y0, x1, y1 = [int(round(v)) for v in roi]
    u, v = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    t = (cam_height + delta) / (rays @ n)
    pts = rays * t[..., None]
    return pts.reshape(-1, 3), np.stack([u.ravel(), v.ravel()], 1)


def roi_for_box(box, shape, grow=1.2, max_y=None):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    H, W = shape[:2]
    gx, gy = grow * bw, max(grow * bh, 0.6 * bw)   # road ring needs some height too
    r = (max(0, x0 - gx), max(0, y0 - gy), min(W, x1 + gx), min(H if max_y is None else max_y, y1 + gy))
    return tuple(int(round(c)) for c in r)


def measure_box_sweep(ref, nbs, K, cam_height, box, boxes_all=(), max_y=None, **kw):
    """End to end: poses, sweep around one box, metric points for measure_in_box.

    Returns dict(points, pix, delta, score, roi, n_views) or None on failure.
    """
    poses, _ = estimate_poses(ref, nbs, boxes_all or [box], K)
    roi = roi_for_box(box, ref.shape, max_y=max_y)
    delta, score, n = plane_sweep(ref, nbs, poses, K, cam_height, roi, **kw)
    if delta is None:
        return None
    pts, pix = height_map_to_points(delta, roi, K, n, cam_height)
    return dict(points=pts, pix=pix, delta=delta, score=score, roi=roi,
                n_views=sum(p is not None for p in poses), poses=poses)


# ---------------------------------------------------------------------------
# Robust camera motion for weak road texture
# ---------------------------------------------------------------------------
def _match_all(g0, g1, mask0=None, mask1=None, ratio=0.8):
    k0, d0 = _detect(g0, mask0)
    k1, d1 = _detect(g1, mask1)
    if d0 is None or d1 is None or len(k0) < 20 or len(k1) < 20:
        return None, None
    mt = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d0, d1, k=2)
    good = [m for m, n2 in (p for p in mt if len(p) == 2) if m.distance < ratio * n2.distance]
    if len(good) < 20:
        return None, None
    return (np.float32([k0[m.queryIdx].pt for m in good]),
            np.float32([k1[m.trainIdx].pt for m in good]))


def _road_alignment_score(a, g, K, R, t_dir, n, s, roi_mask_idx, T):
    """Mean ZNCC of the road region when the neighbour is warped with t = s * t_dir (t/d units)."""
    h, w = a.shape
    M = K @ (R + s * np.outer(t_dir, n)) @ np.linalg.inv(K) @ T
    warped = cv2.warpPerspective(g, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    z = _zncc_maps(a, warped, 15)[roi_mask_idx]
    z = z[np.isfinite(z)]
    return float(z.mean()) if z.size > 500 else -1.0


def estimate_poses_robust(ref, nbs, K, n, boxes=(), hood_y=0.735, sky_y=0.40,
                          band=(0.48, 0.72), scale_range=(0.02, 1.2)):
    """Relative poses using the whole scene for direction and the road for scale.

    n: road normal in the camera (unit, pointing at the road), a mounting
       constant measured once (see calibrate_height.py).
    1. SIFT on everything below the sky line and above the hood, essential
       matrix with RANSAC -> rotation R and unit translation direction.
    2. Distance travelled / camera height: 1D search that maximises the dense
       match of the road band (pothole boxes excluded) under the road homography.
    """
    H, W = ref.shape[:2]
    g0 = _gray(ref)
    m_all = np.zeros((H, W), np.uint8)
    m_all[int(sky_y * H):int(hood_y * H)] = 255
    # dense road band for the scale search, at half resolution for speed
    s2 = 0.5
    y0, y1 = int(band[0] * H), int(band[1] * H)
    x0, x1 = int(0.2 * W), int(0.8 * W)
    T = np.array([[1 / s2, 0, x0], [0, 1 / s2, y0], [0, 0, 1.0]])
    a = cv2.resize(g0[y0:y1, x0:x1], None, fx=s2, fy=s2, interpolation=cv2.INTER_AREA).astype(np.float32)
    keep = np.ones(a.shape, bool)
    for (bx0, by0, bx1, by1) in boxes:
        bw, bh = bx1 - bx0, by1 - by0
        keep[max(0, int((by0 - bh - y0) * s2)):int((by1 + bh - y0) * s2),
             max(0, int((bx0 - bw - x0) * s2)):int((bx1 + bw - x0) * s2)] = False
    idx = np.nonzero(keep)
    Kh = K.copy()
    out = []
    for nb in nbs:
        g1 = _gray(nb)
        p0, p1 = _match_all(g0, g1, m_all, m_all)
        if p0 is None:
            out.append(None)
            continue
        E, inl = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.0)
        if E is None or E.shape != (3, 3):
            out.append(None)
            continue
        ninl, R, t, _ = cv2.recoverPose(E, p0, p1, K, mask=inl)
        t = t.ravel()
        if ninl < 30:
            out.append(None)
            continue
        # neighbour image at half resolution, hood removed
        g = g1.astype(np.float32).copy()
        g[int(hood_y * H):] = np.nan
        g = cv2.resize(g, None, fx=s2, fy=s2, interpolation=cv2.INTER_LINEAR)
        Ks = np.diag([s2, s2, 1.0]) @ Kh
        Ts = np.diag([s2, s2, 1.0]) @ T
        # coarse grid then golden-section refinement on the scale
        grid = np.geomspace(scale_range[0], scale_range[1], 40)
        sc = [_road_alignment_score(a, g, Ks, R, t, n, s, idx, Ts) for s in grid]
        k = int(np.argmax(sc))
        lo, hi = grid[max(0, k - 1)], grid[min(len(grid) - 1, k + 1)]
        f = lambda s: -_road_alignment_score(a, g, Ks, R, t, n, s, idx, Ts)
        gr = (np.sqrt(5) - 1) / 2
        c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
        fc, fd = f(c), f(d)
        for _ in range(20):
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - gr * (hi - lo)
                fc = f(c)
            else:
                lo, c, fc = c, d, fd
                d = lo + gr * (hi - lo)
                fd = f(d)
        s_best = 0.5 * (lo + hi)
        score = -min(fc, fd)
        if score < 0.3:
            out.append(None)
            continue
        out.append(RelPose(R, s_best * t, n, int(ninl), None))
    return out
