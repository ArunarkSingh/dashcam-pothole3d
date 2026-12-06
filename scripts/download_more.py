"""Download extra frames around each LiDAR pothole frame, spaced by distance travelled.

For every frame that already has LiDAR depth, fetch the images from 18 m
before to 4 m after it along the drive, keeping one frame every ~0.25 m.
Slow drives (many frames per metre) therefore stay small.

python scripts/download_more.py germany_day2_7
python scripts/download_more.py germany_5_sw
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from huggingface_hub import HfApi, snapshot_download

from pothole3d.card import CardSequence

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--before", type=float, default=18.0, help="metres of road before each LiDAR frame")
ap.add_argument("--after", type=float, default=4.0, help="metres after")
ap.add_argument("--spacing", type=float, default=0.25, help="keep one frame per this many metres")
a = ap.parse_args()

REPO, ROOT, OUT = "CARD-Data/CARD-Germany-Batch1", "germany_2days", Path("data/card")
seq = CardSequence(OUT / ROOT / a.seq)
ts_of = lambda name: int(Path(name).stem.rsplit("_", 1)[-1])

all_ts = sorted(ts_of(f.path) for f in HfApi().list_repo_tree(
    REPO, path_in_repo=f"{ROOT}/{a.seq}/img/cam_1", repo_type="dataset") if f.path.endswith(".jpg"))
pos = np.array([seq.cam_to_world_ts(t)[:3, 3] for t in all_ts])
travel = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))])   # odometer
idx_of = {t: k for k, t in enumerate(all_ts)}

lidar_ts = [t for t in seq.timestamps if seq._depth_path(t).exists()]
want = set()
for t in lidar_ts:
    k = idx_of[t]
    lo, hi = travel[k] - a.before, travel[k] + a.after
    last = -1e9
    for j in np.nonzero((travel >= lo) & (travel <= hi))[0]:
        if travel[j] - last >= a.spacing or j == k:
            want.add(all_ts[j])
            last = travel[j]
have = set(seq.timestamps)
new = sorted(want - have)
print(f"{len(lidar_ts)} LiDAR frames, {len(want)} frames wanted, {len(new)} new to download (~{len(new) * 0.6:.0f} MB)")
if new:
    pats = [f"{ROOT}/{a.seq}/img/cam_1/cam_1_{t}.jpg" for t in new]
    for k in range(0, len(pats), 400):
        snapshot_download(REPO, repo_type="dataset", local_dir=OUT, allow_patterns=pats[k:k + 400])
print("done")
