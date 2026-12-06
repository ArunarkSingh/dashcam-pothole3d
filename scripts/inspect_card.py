"""Print what a downloaded CARD sequence looks like. Run this first.

python scripts/inspect_card.py /path/to/sequence
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from pothole3d.card import CardSequence

root = Path(sys.argv[1])
for sub in ["img/cam_1", "agg_depth/cam_1", "labels", "export"]:
    d = root / sub
    files = sorted(d.glob("*"))[:3] if d.exists() else []
    print(f"{sub:18s} {'missing' if not d.exists() else len(list(d.glob('*')))} files, e.g. {[f.name for f in files]}")

seq = CardSequence(root)
print("\nimages:", len(seq), " labelled frames:", len(seq._labels))
print("intrinsics K:\n", seq.intr.K, "\ndist:", seq.intr.dist, " size:", seq.intr.width, seq.intr.height)
print("label class counts:", seq.label_counts(),
      "\n-> potholes are 'negative' topography; check a few boxes visually to pick the class id")
for i in range(len(seq)):
    if seq.boxes(i):
        pts = seq.gt_points(i)
        print(f"\nfirst labelled frame {i}: boxes {seq.boxes(i)}")
        if pts is not None:
            print(f"GT points: {len(pts)}, z range {np.nanmin(pts[:, 2]):.1f}-{np.nanmax(pts[:, 2]):.1f} m")
        break
