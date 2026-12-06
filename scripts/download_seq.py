"""Download only the frames needed to evaluate potholes in one CARD sequence."""
import argparse
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--cls", type=int, default=0, help="0 = pothole")
ap.add_argument("--min-y", type=float, default=0.6, help="box centre must be below this fraction of image height")
ap.add_argument("--max-frames", type=int, default=40)
ap.add_argument("--context", type=int, default=3, help="neighbour frames each side for VGGT")
a = ap.parse_args()

REPO, ROOT, OUT = "CARD-Data/CARD-Germany-Batch1", "germany_2days", Path("data/card")
ts = lambda name: int(Path(name).stem.rsplit("_", 1)[-1])

# all image timestamps in this sequence, in time order
api = HfApi()
all_ts = sorted(ts(f.path) for f in api.list_repo_tree(
    REPO, path_in_repo=f"{ROOT}/{a.seq}/img/cam_1", repo_type="dataset") if f.path.endswith(".jpg"))
pos = {t: i for i, t in enumerate(all_ts)}

# frames with a close-range pothole box (labels were downloaded by scan_labels.py)
cands = []
for lab in (OUT / ROOT / a.seq / "labels").glob("cam_1_*.txt"):
    for line in lab.read_text().splitlines():
        p = line.split()
        if len(p) >= 5 and int(float(p[0])) == a.cls and float(p[2]) >= a.min_y:
            cands.append(ts(lab))
            break
cands = sorted(t for t in cands if t in pos)
picked = [cands[i] for i in np.linspace(0, len(cands) - 1, min(a.max_frames, len(cands))).astype(int)] if cands else []
print(f"{len(cands)} close-range pothole frames, downloading {len(picked)}")

imgs = {all_ts[j] for t in picked for j in range(pos[t] - a.context, pos[t] + a.context + 1) if 0 <= j < len(all_ts)}
patterns = ([f"{ROOT}/{a.seq}/img/cam_1/cam_1_{t}.jpg" for t in sorted(imgs)] +
            [f"{ROOT}/{a.seq}/agg_depth/cam_1/cam_1_{t}.npz" for t in picked] +
            [f"{ROOT}/{a.seq}/export/output.laz.trajectory.json"])
print(f"{len(imgs)} images + {len(picked)} depth files, about {len(imgs) * 0.5 + len(picked) * 7 + 8:.0f} MB")
snapshot_download(REPO, repo_type="dataset", local_dir=OUT, allow_patterns=patterns)
print("done:", OUT / ROOT / a.seq)