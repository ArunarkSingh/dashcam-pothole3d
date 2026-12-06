"""Render a synthetic road with a pothole as a per-pixel point map.

Mimics what a reconstruction model (VGGT) outputs: one 3D point per pixel,
in the camera frame (X right, Y down, Z forward).
"""
from __future__ import annotations

import numpy as np


def render_pothole(*, W=518, H=518, fov_deg=70.0, cam_height=1.4, pitch_deg=12.0,
                   centre=(0.3, 6.0), radii=(0.45, 0.30), depth=0.06,
                   wall_power=6, noise=0.003, seed=0):
    """Ray-cast a pinhole camera onto a flat road with an elliptical pothole.

    centre: pothole centre on the road (lateral x, forward z) in metres
    radii:  semi-axes (lateral, forward) in metres
    depth:  max depth in metres; profile depth*(1 - r^wall_power) gives steep walls
    Returns points (H*W,3), pix (H*W,2), K, and ground-truth dict.
    """
    rng = np.random.default_rng(seed)
    f = 0.5 * W / np.tan(np.radians(fov_deg) / 2)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    pix = np.stack([u.ravel(), v.ravel()], 1)
    rays = np.stack([(pix[:, 0] - K[0, 2]) / f, (pix[:, 1] - K[1, 2]) / f,
                     np.ones(len(pix))], 1)
    # world: Y down, camera at origin pitched down by pitch_deg; road at y=+h
    p = np.radians(pitch_deg)
    R = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    rw = rays @ R.T  # rays in a level world frame

    pts_w = np.full((len(rw), 3), np.nan)
    down = rw[:, 1] > 1e-6
    # march along each ray from the road plane down to the pothole floor and
    # take the first surface hit, so the near rim correctly occludes the hole
    cx, cz = centre
    a, b = radii
    ry = np.where(down, rw[:, 1], np.nan)
    t0, t1 = cam_height / ry, (cam_height + depth) / ry
    steps = np.linspace(0, 1, 400)
    t_hit = t1.copy()
    found = np.zeros(len(rw), bool)
    for s in steps:
        t = t0 + s * (t1 - t0)
        x, z = t * rw[:, 0], t * rw[:, 2]
        r = np.sqrt(((x - cx) / a) ** 2 + ((z - cz) / b) ** 2)
        hole = np.where(r < 1, depth * (1 - np.clip(r, 0, 1) ** wall_power), 0.0)
        hit = (~found) & (t * ry >= cam_height + hole - 1e-9)
        t_hit[hit] = t[hit]
        found |= hit
    pts_w = rw * t_hit[:, None]
    pts_w += rng.normal(0, noise, pts_w.shape) * (pts_w[:, 2:3] / 5.0)  # noise grows with range
    pts_c = pts_w @ R  # back to camera frame
    pts_c[~down] = np.nan
    pts_c[pts_c[:, 2] > 40] = np.nan

    # ground-truth area where depth exceeds a 2 cm threshold
    r_thr = (1 - 0.02 / depth) ** (1 / wall_power)
    gt = dict(area_full_m2=np.pi * a * b, area_2cm_m2=np.pi * a * b * r_thr ** 2,
              depth_m=depth, length_m=2 * max(a, b), width_m=2 * min(a, b))

    # pixel bounding box of the pothole rim
    th = np.linspace(0, 2 * np.pi, 200)
    rim_w = np.stack([cx + a * np.cos(th), np.full_like(th, cam_height),
                      cz + b * np.sin(th)], 1)
    rim_c = rim_w @ R
    uv = (rim_c @ K.T)
    uv = uv[:, :2] / uv[:, 2:3]
    box = (*uv.min(0), *uv.max(0))
    return pts_c, pix, K, gt, box
