"""Measure a pothole in your own phone or dashcam video.

python scripts/run_video.py clip.mp4 --frame 120 --cam-height 1.35 --select
  --frame       reference frame where the pothole is about 3-4.5 m ahead
  --select      draw the box with the mouse (needs a display)
  --box x0 y0 x1 y1   or give the box in original pixels
  --stride      frame step for neighbours (use 2-3 for 60 fps video)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2

from pothole3d.geometry import measure_in_box, split_box_and_ring
from pothole3d.recon import reconstruct
from pothole3d.scale import metric_scale_from_height
from pothole3d.viz import overlay, footprint_png

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--frame", type=int, required=True)
ap.add_argument("--cam-height", type=float, required=True)
ap.add_argument("--box", type=float, nargs=4)
ap.add_argument("--select", action="store_true")
ap.add_argument("--stride", type=int, default=3)
ap.add_argument("--before", type=int, default=3)
ap.add_argument("--after", type=int, default=3)
ap.add_argument("--out", default="results/video")
a = ap.parse_args()

cap = cv2.VideoCapture(a.video)
want = [a.frame] + [a.frame + k * a.stride for k in range(-a.before, a.after + 1) if k != 0]
frames = {}
for j in sorted(f for f in want if f >= 0):
    cap.set(cv2.CAP_PROP_POS_FRAMES, j)
    ok, im = cap.read()
    if ok:
        frames[j] = im
imgs = [frames[j] for j in want if j in frames]
ref = imgs[0]

# phone video is usually not square; centre-crop to square so VGGT sees no distortion
h, w = ref.shape[:2]
s = min(h, w)
y0, x0 = (h - s) // 2, (w - s) // 2
imgs = [im[y0:y0 + s, x0:x0 + s] for im in imgs]

if a.select:
    r = cv2.selectROI("draw pothole box, then ENTER", imgs[0])
    cv2.destroyAllWindows()
    box = (r[0], r[1], r[0] + r[2], r[1] + r[3])
elif a.box:
    box = (a.box[0] - x0, a.box[1] - y0, a.box[2] - x0, a.box[3] - y0)
else:
    ap.error("give --box or --select")

rec = reconstruct(imgs)
sx, sy = rec["scale_xy"]
box_r = (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)
H, W = rec["size"]
inb, _ = split_box_and_ring(rec["points"], rec["pix"], box_r, ring=0.2)
scale, _ = metric_scale_from_height(rec["points"], rec["pix"], H, W, a.cam_height, exclude=inb)
pts = rec["points"] * scale
m, dbg = measure_in_box(pts, rec["pix"], box_r, return_debug=True)

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
stem = Path(a.video).stem + f"_f{a.frame}"
cv2.imwrite(str(out / f"{stem}.jpg"), overlay(imgs[0], rec["pix"], pts, dbg, m, box_r,
                                                "camera only", scale_xy=rec["scale_xy"],
                                                offset_xy=rec.get("offset_xy", (0, 0))))
if dbg is not None:
    footprint_png(dbg, out / f"{stem}_top.png")
(out / f"{stem}.json").write_text(json.dumps(m.to_dict(), indent=2))
print(json.dumps(m.to_dict(), indent=2))
