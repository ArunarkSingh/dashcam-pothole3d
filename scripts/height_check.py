"""Overlay LiDAR height-above-road on the image, and print per-box depth statistics."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from pothole3d.card import CardSequence
from pothole3d.geometry import fit_plane_ransac, split_box_and_ring
from pothole3d.scale import road_region_mask

seq = CardSequence(sys.argv[1])
W, H = seq.intr.width, seq.intr.height
out = Path("data/preview")
out.mkdir(parents=True, exist_ok=True)
frames = [i for i in range(len(seq)) if seq._depth_path(seq.timestamps[i]).exists() and seq.boxes(i, cls=0)]

# 1) overlay for two frames
for i in frames[:2]:
    gt = seq.gt_points(i)
    pix = seq.project(gt)
    road = road_region_mask(pix, H, W) & (gt[:, 2] > 2) & (gt[:, 2] < 15)
    plane, _ = fit_plane_ransac(gt[road], thresh=0.03)
    h = plane.signed_dist(gt)                     # + above road, - below
    keep = (gt[:, 2] > 1) & (gt[:, 2] < 25) & (np.abs(h) < 0.3)
    keep &= (pix[:, 0] >= 0) & (pix[:, 0] < W) & (pix[:, 1] >= 0) & (pix[:, 1] < H)
    idx = np.flatnonzero(keep)[::3]
    v = np.clip((h[idx] + 0.05) / 0.10, 0, 1)    # -5 cm -> 0 (blue), +5 cm -> 1 (red)
    cols = cv2.applyColorMap((v * 255).astype(np.uint8)[:, None], cv2.COLORMAP_COOL)[:, 0]
    img = seq.image(i)
    lay = img.copy()
    for (u, w), c in zip(pix[idx].astype(int), cols):
        cv2.circle(lay, (u, w), 2, tuple(int(k) for k in c), -1)
    img = cv2.addWeighted(lay, 0.7, img, 0.3, 0)
    for _, b in seq.boxes(i, cls=0):
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 255), 4)
    dst = out / f"height_overlay_f{i}.jpg"
    cv2.imwrite(str(dst), cv2.resize(img, (W // 2, H // 2)))
    print("saved", dst, f"(camera height {plane.camera_height:.3f} m)")

# 2) per-box statistics for boxes within 10 m
print(f"\n{'frame':>5} {'range':>5} {'road_noise_cm':>13} {'p95_below_cm':>12} {'p99_below_cm':>12} {'max_below_cm':>12} {'n_below_1cm':>11} {'n_below_2cm':>11}")
for i in frames:
    gt = seq.gt_points(i)
    pix = seq.project(gt)
    for _, box in seq.boxes(i, cls=0):
        inb, ring = split_box_and_ring(gt, pix, box)
        if inb.sum() < 50 or ring.sum() < 50:
            continue
        rng = np.median(np.linalg.norm(gt[inb], axis=1))
        if rng > 10:
            continue
        plane, inl = fit_plane_ransac(gt[ring], thresh=0.015)
        r = plane.signed_dist(gt[ring][inl])
        noise = 1.4826 * np.median(np.abs(r - np.median(r)))   # robust std
        below = -plane.signed_dist(gt[inb])
        print(f"{i:5d} {rng:5.1f} {noise * 100:13.2f} {np.percentile(below, 95) * 100:12.2f} "
              f"{np.percentile(below, 99) * 100:12.2f} {below.max() * 100:12.2f} "
              f"{(below > 0.01).sum():11d} {(below > 0.02).sum():11d}")