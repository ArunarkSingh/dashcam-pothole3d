"""Download a few labelled frames and draw their boxes, coloured by class."""
import sys
from pathlib import Path

import cv2
from huggingface_hub import hf_hub_download

REPO = "CARD-Data/CARD-Germany-Batch1"
SEQ = sys.argv[1] if len(sys.argv) > 1 else "germany_13"
N = 3  # images per class
root = Path("data/card/germany_2days") / SEQ
out = Path("data/preview")
out.mkdir(parents=True, exist_ok=True)
colours = {0: (0, 0, 255), 1: (0, 255, 0)}  # class 0 red, class 1 green

picked = {0: [], 1: []}
for lab in sorted((root / "labels").glob("cam_1_*.txt")):
    classes = {int(float(l.split()[0])) for l in lab.read_text().splitlines() if l.strip()}
    for c in classes:
        if len(picked[c]) < N:
            picked[c].append(lab)
    if all(len(v) >= N for v in picked.values()):
        break

for c, labs in picked.items():
    for lab in labs:
        rel = f"germany_2days/{SEQ}/img/cam_1/{lab.stem}.jpg"
        img = cv2.imread(hf_hub_download(REPO, rel, repo_type="dataset", local_dir="data/card"))
        H, W = img.shape[:2]
        for line in lab.read_text().splitlines():
            k, xc, yc, bw, bh = map(float, line.split()[:5])
            x0, y0 = int((xc - bw / 2) * W), int((yc - bh / 2) * H)
            x1, y1 = int((xc + bw / 2) * W), int((yc + bh / 2) * H)
            cv2.rectangle(img, (x0, y0), (x1, y1), colours[int(k)], 6)
            cv2.putText(img, f"class {int(k)}", (x0, max(40, y0 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, colours[int(k)], 4)
        dst = out / f"class{c}_{lab.stem}.jpg"
        cv2.imwrite(str(dst), cv2.resize(img, (W // 2, H // 2)))
        print("saved", dst)