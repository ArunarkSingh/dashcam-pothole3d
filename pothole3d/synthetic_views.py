"""Render a textured road with a pothole from several camera positions.

Used to test the plane sweep: the camera drives forward along +Z, pitched
down, like a dashcam. Ground truth is known exactly.
World frame: X right, Y down, Z forward. Road surface at Y = cam_height.
"""
from __future__ import annotations

import cv2
import numpy as np


def make_texture(seed=0, res=0.005, x_range=(-5, 5), z_range=(-6, 25)):
    """Asphalt-like random texture sampled on the road, res metres per texel."""
    rng = np.random.default_rng(seed)
    w = int((x_range[1] - x_range[0]) / res)
    h = int((z_range[1] - z_range[0]) / res)
    tex = np.zeros((h, w), np.float32)
    for k, amp in [(1, 0.5), (3, 0.3), (9, 0.2), (27, 0.12)]:
        small = rng.random((h // (k * 4) + 2, w // (k * 4) + 2)).astype(np.float32)
        tex += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    return dict(img=(40 + 170 * tex).astype(np.float32), res=res, x0=x_range[0], z0=z_range[0])


def pitch_matrix(pitch_deg):
    p = np.radians(pitch_deg)
    # camera -> world rotation: camera looks forward and pitched down
    return np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])


def render_view(cam_z, *, tex, W=1124, H=1126, f=777.0, cam_height=1.82, pitch_deg=6.0,
                centre=(0.3, 6.5), radii=(0.30, 0.22), depth=0.045, wall_power=4, steps=160):
    """Grayscale image of the road from a camera at (0, 0, cam_z) in world coords."""
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    R = pitch_matrix(pitch_deg)
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    rays = np.stack([(u - K[0, 2]) / f, (v - K[1, 2]) / f, np.ones_like(u)], -1).reshape(-1, 3)
    rw = rays @ R.T
    down = rw[:, 1] > 1e-6
    ry = np.where(down, rw[:, 1], np.nan)
    t0, t1 = cam_height / ry, (cam_height + depth) / ry
    cx, cz = centre
    a, b = radii
    t_hit = t1.copy()
    found = np.zeros(len(rw), bool)
    for s in np.linspace(0, 1, steps):
        t = t0 + s * (t1 - t0)
        x, z = t * rw[:, 0], cam_z + t * rw[:, 2]
        r = np.sqrt(((x - cx) / a) ** 2 + ((z - cz) / b) ** 2)
        hole = np.where(r < 1, depth * (1 - np.clip(r, 0, 1) ** wall_power), 0.0)
        hit = (~found) & (t * ry >= cam_height + hole - 1e-9)
        t_hit[hit] = t[hit]
        found |= hit
    X = rw[:, 0] * t_hit
    Z = cam_z + rw[:, 2] * t_hit
    mx = ((X - tex["x0"]) / tex["res"]).astype(np.float32)
    mz = ((Z - tex["z0"]) / tex["res"]).astype(np.float32)
    mx[~down] = -1
    img = cv2.remap(tex["img"], mx.reshape(H, W), mz.reshape(H, W), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=230)
    # pothole floor slightly darker, as in real asphalt
    Y = rw[:, 1] * t_hit
    dip = np.clip((Y - cam_height) / max(depth, 1e-6), 0, 1).reshape(H, W)
    img = img * (1 - 0.25 * dip)
    return np.clip(img, 0, 255).astype(np.uint8), K


def ground_truth(centre=(0.3, 6.5), radii=(0.30, 0.22), depth=0.045, wall_power=4, thresh=0.02):
    a, b = radii
    r_thr = (1 - thresh / depth) ** (1 / wall_power)
    return dict(area_full_m2=np.pi * a * b, area_2cm_m2=np.pi * a * b * r_thr ** 2, depth_m=depth)


def pothole_box(cam_z, K, centre, radii, cam_height=1.82, pitch_deg=6.0):
    """Pixel bounding box of the pothole rim seen from a camera at cam_z."""
    R = pitch_matrix(pitch_deg)
    th = np.linspace(0, 2 * np.pi, 200)
    rim_w = np.stack([centre[0] + radii[0] * np.cos(th), np.full_like(th, cam_height),
                      centre[1] + radii[1] * np.sin(th) - cam_z], 1)
    rim_c = rim_w @ R
    uv = rim_c @ K.T
    uv = uv[:, :2] / uv[:, 2:3]
    return (*uv.min(0), *uv.max(0))
