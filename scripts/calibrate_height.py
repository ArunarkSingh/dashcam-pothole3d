"""Estimate the camera's mounting height from LiDAR ground truth.

This is the CARD equivalent of tape-measuring your dashcam height once.
python scripts/calibrate_height.py /path/to/sequence [--frames 50]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from pothole3d.card import CardSequence
from pothole3d.geometry import fit_plane_ransac
from pothole3d.scale import road_region_mask

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--frames", type=int, default=50)
a = ap.parse_args()

seq = CardSequence(a.seq)
W, H = seq.intr.width, seq.intr.height
hs, ns = [], []
for i in np.linspace(0, len(seq) - 1, a.frames).astype(int):
    pts = seq.gt_points(i)
    if pts is None:
        continue
    pix = seq.project(pts)
    m = road_region_mask(pix, H, W) & (pts[:, 2] > 2) & (pts[:, 2] < 15)
    if m.sum() < 200:
        continue
    plane, _ = fit_plane_ransac(pts[m], thresh=0.03)
    hs.append(plane.camera_height)
    ns.append(-plane.n)          # normal pointing from the camera to the road
hs = np.array(hs)
n_med = np.median(np.array(ns), 0)
n_med /= np.linalg.norm(n_med)
print(f"camera height: median {np.median(hs):.3f} m, std {hs.std():.3f} m over {len(hs)} frames")
print(f"road normal in camera: {np.round(n_med, 4).tolist()} (tilt {np.degrees(np.arcsin(n_med[2])):.2f} deg)")
import json
calib = dict(cam_height=float(np.median(hs)), road_normal=n_med.tolist(), frames=len(hs))
(seq.root / "calib.json").write_text(json.dumps(calib, indent=2))
print(f"saved {seq.root / 'calib.json'}  (pass --cam-height {np.median(hs):.2f} to run_eval.py for vggt)")
