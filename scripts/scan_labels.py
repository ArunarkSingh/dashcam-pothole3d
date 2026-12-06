"""Find CARD sequences and frames that contain labelled road irregularities."""
import csv
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO = "CARD-Data/CARD-Germany-Batch1"
ROOT = "germany_2days"
OUT = Path("data/card")

api = HfApi()
seqs = [i.path.split("/")[-1] for i in api.list_repo_tree(REPO, path_in_repo=ROOT, repo_type="dataset")
        if not hasattr(i, "size") and "night" not in i.path]

rows = []
for s in seqs:
    files = api.list_repo_tree(REPO, path_in_repo=f"{ROOT}/{s}/labels", repo_type="dataset")
    nonempty = [f.path for f in files if hasattr(f, "size") and f.size > 0 and "/cam_1_" in f.path]
    counts = Counter()
    if nonempty:
        snapshot_download(REPO, repo_type="dataset", local_dir=OUT, allow_patterns=nonempty)
        for p in nonempty:
            for line in (OUT / p).read_text().splitlines():
                if line.strip():
                    counts[int(float(line.split()[0]))] += 1
    rows.append(dict(seq=s, labelled_frames=len(nonempty), **{f"class_{k}": v for k, v in sorted(counts.items())}))
    print(f"{s:28s} labelled frames {len(nonempty):4d}   boxes by class {dict(sorted(counts.items()))}")

keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "seq", k))
with open(OUT / "label_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys, restval=0)
    w.writeheader()
    w.writerows(rows)
print(f"saved {OUT / 'label_summary.csv'}")