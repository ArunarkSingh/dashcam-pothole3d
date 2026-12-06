"""Show what VGGT receives and what it returns for one pothole.

Saves to --out:
  <road>_p<pid>.png   top: the 12 crops exactly as VGGT receives them (offset along the drive on each)
                      bottom: VGGT depth, VGGT confidence, height vs the road plane (VGGT),
                      and the same height map from LiDAR when that frame has LiDAR
  <road>_p<pid>.ply   the reconstructed road patch as a coloured point cloud
                      (open in MeshLab, CloudCompare or https://3dviewer.net)

python scripts/show_vggt.py data/card/germany_2days/germany_day2_10 --pid 0
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pothole3d.card import CardSequence
from pothole3d.geometry import fit_plane_ransac, measure_in_box, split_box_and_ring
from pothole3d.recon import make_crop, reconstruct
from pothole3d.scale import metric_scale_from_height
from pothole3d.tracks import label_box_near, lidar_potholes, project_pothole, select_refs

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--pid", type=int, default=0)
ap.add_argument("--crop", type=int, default=640)
ap.add_argument("--hood-y", type=float, default=0.735)
ap.add_argument("--targets", type=float, nargs="+",
                default=[-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.4, 0.8, 1.2, 1.6, 2.0])
ap.add_argument("--out", default="results/vggt_view")
a = ap.parse_args()

seq = CardSequence(a.seq)
K, W, H = seq.intr.K, seq.intr.width, seq.intr.height
cam_h = json.loads((seq.root / "calib.json").read_text())["cam_height"]
road = Path(a.seq).name
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

p = next((q for q in lidar_potholes(seq) if q.pid == a.pid), None)
if p is None:
    sys.exit(f"no pothole {a.pid} in {road}")

# reference frame: prefer one 5-9 m ahead that also has LiDAR, so we can compare
cands = []
for i, ts in enumerate(seq.timestamps):
    if not seq._depth_path(ts).exists():
        continue
    box, rng = project_pothole(seq, p, ts)
    if box is not None and box[3] <= (a.hood_y - 0.04) * H and 5.0 <= rng <= 9.0:
        cands.append((abs(rng - 6.5), i, box, rng))
if cands:
    _, i, pbox, rng = min(cands)
    has_lidar = True
else:
    i, pbox, rng = select_refs(seq, p, hood_y=a.hood_y)[0]
    has_lidar = False
box = label_box_near(seq, i, pbox) or pbox

# neighbours by distance driven
T_all = [seq.cam_to_world_ts(t) for t in seq.timestamps]
pos = np.array([T[:3, 3] for T in T_all])
d = (pos - pos[i]) @ T_all[i][:3, 2]
nb, used = [], {i}
for tg in a.targets:
    for j in np.argsort(np.abs(d - tg)):
        if abs(d[j] - tg) > 0.25:
            break
        if j not in used:
            nb.append(int(j))
            used.add(j)
            break
print(f"{road} pothole {p.pid}: reference frame {i} ({rng:.1f} m ahead), {len(nb)} neighbours, LiDAR in this frame: {has_lidar}")

frames = [seq.image(i)] + [seq.image(j) for j in nb]
crop = make_crop(box, W, H, a.crop, bottom_frac=a.hood_y)
rec = reconstruct(frames, crop=crop, K_known=K)
Hr, Wr = rec["size"]
sx, sy = rec["scale_xy"]
ox, oy = rec["offset_xy"]
box_r = ((box[0] - ox) * sx, (box[1] - oy) * sy, (box[2] - ox) * sx, (box[3] - oy) * sy)
pts, pix = rec["points"], rec["pix"]

# metric scale from camera height, then height relative to the local road plane
inb, _ = split_box_and_ring(pts, pix, box_r, ring=0.2)
s, _ = metric_scale_from_height(pts, pix, Hr, Wr, cam_h, exclude=inb)
P = pts * s
_, ring = split_box_and_ring(P, pix, box_r, ring=1.0)
plane, _ = fit_plane_ransac(P[ring], thresh=0.015)
below = (-plane.signed_dist(P) * 100).reshape(Hr, Wr)          # cm below the road, + = deeper
m = measure_in_box(P, pix, box_r)
print(f"VGGT depth {100 * m.max_depth_m:.1f} cm | LiDAR depth {100 * p.gt_depth:.1f} cm")

# the 12 crops as VGGT receives them
x0, y0, x1, y1 = crop
thumbs = []
for k, im in enumerate(frames):
    c = cv2.resize(im[y0:y1, x0:x1], (Wr, Hr), interpolation=cv2.INTER_AREA)
    off = 0.0 if k == 0 else d[nb[k - 1]]
    lab = "reference" if k == 0 else f"{off:+.1f} m"
    cv2.putText(c, lab, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    if k == 0:
        cv2.rectangle(c, (int(box_r[0]), int(box_r[1])), (int(box_r[2]), int(box_r[3])), (0, 220, 255), 2)
    thumbs.append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
while len(thumbs) % 4:
    thumbs.append(np.zeros_like(thumbs[0]))
montage = np.vstack([np.hstack(thumbs[r:r + 4]) for r in range(0, len(thumbs), 4)])

fig = plt.figure(figsize=(16, 11))
gs = fig.add_gridspec(2, 4, height_ratios=[1.35, 1])
ax = fig.add_subplot(gs[0, :])
ax.imshow(montage)
ax.set_title(f"What VGGT receives: {len(frames)} crops of {Wr} x {Hr} px (cut from {x1 - x0} x {y1 - y0} px of a {W} x {H} frame)")
ax.axis("off")


def outline(ax_):
    ax_.add_patch(plt.Rectangle((box_r[0], box_r[1]), box_r[2] - box_r[0], box_r[3] - box_r[1],
                                fill=False, ec="gold", lw=1.5))
    ax_.set_xlim(0, Wr)
    ax_.set_ylim(Hr, 0)
    ax_.set_xticks([])
    ax_.set_yticks([])


depth = (P[:, 2]).reshape(Hr, Wr)
ax = fig.add_subplot(gs[1, 0])
im_ = ax.imshow(depth, cmap="viridis")
outline(ax)
ax.set_title("VGGT depth (m, after scaling)")
fig.colorbar(im_, ax=ax, fraction=0.035)

ax = fig.add_subplot(gs[1, 1])
im_ = ax.imshow(rec["conf"].reshape(Hr, Wr), cmap="magma")
outline(ax)
ax.set_title("VGGT confidence (lowest 20% dropped)")
fig.colorbar(im_, ax=ax, fraction=0.035)

ax = fig.add_subplot(gs[1, 2])
im_ = ax.imshow(below, cmap="RdBu", vmin=-6, vmax=6)
outline(ax)
ax.set_title(f"VGGT: cm below road (blue)\nmeasured depth {100 * m.max_depth_m:.1f} cm")
fig.colorbar(im_, ax=ax, fraction=0.035)

ax = fig.add_subplot(gs[1, 3])
if has_lidar:
    gt = seq.gt_points(i)
    uv = (seq.project(gt) - [ox, oy]) * [sx, sy]
    keep = (uv[:, 0] >= 0) & (uv[:, 0] < Wr) & (uv[:, 1] >= 0) & (uv[:, 1] < Hr)
    gt, uv = gt[keep], uv[keep]
    _, ring_l = split_box_and_ring(gt, uv, box_r, ring=1.0)
    plane_l, _ = fit_plane_ransac(gt[ring_l], thresh=0.015)
    bl = -plane_l.signed_dist(gt) * 100
    sc = ax.scatter(uv[:, 0], uv[:, 1], c=bl, s=1.5, cmap="RdBu", vmin=-6, vmax=6)
    ax.set_title(f"LiDAR: cm below road (blue)\npothole depth {100 * p.gt_depth:.1f} cm")
    fig.colorbar(sc, ax=ax, fraction=0.035)
else:
    ax.text(0.5, 0.5, "no LiDAR for this frame", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("LiDAR")
outline(ax)
fig.tight_layout()
png = out / f"{road}_p{p.pid:02d}.png"
fig.savefig(png, dpi=110)
print(f"saved {png}")

# coloured point cloud of the road patch
ref_rgb = cv2.cvtColor(cv2.resize(frames[0][y0:y1, x0:x1], (Wr, Hr), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2RGB).reshape(-1, 3)
ok = np.isfinite(P).all(1)
ply = out / f"{road}_p{p.pid:02d}.ply"
with open(ply, "w") as f:
    f.write(f"ply\nformat ascii 1.0\nelement vertex {ok.sum()}\nproperty float x\nproperty float y\n"
            "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    for (x, y, z), (r, g, b) in zip(P[ok], ref_rgb[ok]):
        f.write(f"{x:.4f} {-y:.4f} {-z:.4f} {r} {g} {b}\n")      # y up, looking along -z
print(f"saved {ply}")
