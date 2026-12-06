"""Overlay and top-down plots for the demo."""
from __future__ import annotations

import cv2
import numpy as np


def overlay(img_bgr, pix, points, dbg, m, box, title="", scale_xy=(1.0, 1.0), offset_xy=(0, 0)):
    """Draw the box, pothole pixels coloured by depth, and the measurements.

    pix and box are in network pixels: original = pix / scale + offset.
    """
    out = img_bgr.copy()
    sx, sy = scale_xy
    ox, oy = offset_xy
    x0, y0, x1, y1 = [int(round(c)) for c in (box[0] / sx + ox, box[1] / sy + oy,
                                              box[2] / sx + ox, box[3] / sy + oy)]
    if (sx, sy) != (1.0, 1.0) or (ox, oy) != (0, 0):
        cx1 = int(round(ox + (pix[:, 0].max() + 0.5) / sx))
        cy1 = int(round(oy + (pix[:, 1].max() + 0.5) / sy))
        cv2.rectangle(out, (int(ox), int(oy)), (cx1, cy1), (255, 255, 255), max(2, out.shape[1] // 800))
    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 255), max(2, out.shape[1] // 500))
    if dbg is not None:
        idx = dbg["box_idx"][dbg["sel_idx"]]
        plane = dbg["plane"]
        depth = -plane.signed_dist(points[idx])
        d = np.clip(depth / max(1e-3, np.percentile(depth, 95)), 0, 1)
        cols = cv2.applyColorMap((d * 255).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]
        px = (pix[idx] / np.array([sx, sy]) + np.array([ox, oy])).astype(int)
        r = max(1, int(round(1 / min(sx, sy) / 2)))
        lay = out.copy()
        for (u, v), c in zip(px, cols):
            cv2.circle(lay, (u, v), r, tuple(int(k) for k in c), -1)
        out = cv2.addWeighted(lay, 0.6, out, 0.4, 0)
    fs = max(0.55, out.shape[1] / 1400)
    lines = [title] if title else []
    if m.ok:
        lines += [f"area {m.area_m2:.3f} m2   depth {m.max_depth_m * 100:.1f} cm",
                  f"L x W {m.length_m:.2f} x {m.width_m:.2f} m   range {m.range_m:.1f} m",
                  "reliable" if m.reliable else "LOW CONFIDENCE (too far or too few points)"]
    else:
        lines += [f"not measured: {m.note}"]
    for k, t in enumerate(lines):
        y = int(40 * fs * (k + 1)) + 10
        cv2.putText(out, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), int(5 * fs) + 2)
        cv2.putText(out, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), int(2 * fs) + 1)
    return out


def footprint_png(dbg, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fp, cell = dbg["footprint"], dbg["cell"]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(fp.T, origin="lower", extent=[0, fp.shape[0] * cell, 0, fp.shape[1] * cell], cmap="Greys")
    ax.set_xlabel("lateral (m)")
    ax.set_ylabel("forward (m)")
    ax.set_title(title or "pothole opening, top-down")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
