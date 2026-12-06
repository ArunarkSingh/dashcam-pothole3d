"""Monocular multi-frame reconstruction with VGGT (facebookresearch/vggt).

Install on a GPU machine:
    pip install git+https://github.com/facebookresearch/vggt.git

Output: per-pixel 3D points for the reference frame, in that camera's frame,
up to an unknown scale. Use pothole3d.scale.metric_scale_from_height to fix it.
"""
from __future__ import annotations

import cv2
import numpy as np

_MODEL = None


def _get_model(device):
    global _MODEL
    if _MODEL is None:
        import torch
        from vggt.models.vggt import VGGT  # imported lazily: GPU machine only
        m = VGGT.from_pretrained("facebook/VGGT-1B")
        m.aggregator.to(dtype=torch.bfloat16)  # big transformer in half precision
        _MODEL = m.to(device).eval()           # heads stay full precision
    return _MODEL


def _prep(images_bgr, out_wh):
    """Resize to out_wh (both multiples of 14) and stack as (S,3,H,W) in [0,1]."""
    import torch
    arr = [cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), out_wh,
                      interpolation=cv2.INTER_AREA) for im in images_bgr]
    t = torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).float() / 255.0
    return t


def make_crop(box, img_w, img_h, crop_w, bottom_frac=0.72, aspect=0.65):
    """Crop window of width crop_w on the road ahead, centred on the box,
    with its bottom edge at the hood line. Returns (x0, y0, x1, y1) ints."""
    crop_h = int(round(crop_w * aspect))
    cx = 0.5 * (box[0] + box[2])
    x0 = int(np.clip(cx - crop_w / 2, 0, img_w - crop_w))
    y1 = int(bottom_frac * img_h)
    y0 = max(0, y1 - crop_h)
    return x0, y0, x0 + crop_w, y1


def reconstruct(images_bgr: list[np.ndarray], size: int = 518, conf_pct: float = 20.0,
                device: str | None = None, crop=None, K_known=None) -> dict:
    """Reconstruct the first image of the list using all images as context.

    images_bgr[0] is the reference frame; put neighbours after it.
    crop: optional (x0, y0, x1, y1) window in original pixels, applied to every
      frame before resizing. Cropping the road ahead gives VGGT more pixels on
      the pothole than shrinking the whole frame.
    Returns dict with:
      points (N,3)          camera-frame points of the reference frame (unscaled)
      pix    (N,2)          pixel coords in the network image
      scale_xy, offset_xy   network pixel = (original pixel - offset) * scale
      conf   (N,)           VGGT depth confidence
    K_known: optional 3x3 intrinsics of the original (undistorted) image. If
      given, the depth map is unprojected with the true camera instead of
      VGGT's own focal-length guess, which is often wrong on narrow crops.
    Low-confidence pixels (bottom conf_pct percent) are set to NaN.
    """
    import torch
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = _get_model(device)
    h0, w0 = images_bgr[0].shape[:2]
    if crop is not None:
        x0, y0, x1, y1 = crop
        images_bgr = [im[y0:y1, x0:x1] for im in images_bgr]
        out_w = size
        out_h = max(14, int(round((y1 - y0) * size / (x1 - x0) / 14)) * 14)
        offset = (x0, y0)
        cw, ch = x1 - x0, y1 - y0
    else:
        out_w = out_h = size
        offset = (0, 0)
        cw, ch = w0, h0
    imgs = _prep(images_bgr, (out_w, out_h)).to(device)
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=(device == "cuda")):
            pred = model(imgs)
    _, intri = pose_encoding_to_extri_intri(pred["pose_enc"], imgs.shape[-2:])
    depth = pred["depth"][0, 0, ..., 0].float().cpu().numpy()       # (H,W)
    conf = pred["depth_conf"][0, 0].float().cpu().numpy()            # (H,W)
    K_pred = intri[0, 0].float().cpu().numpy()

    # unproject the reference depth (frame 0 = identity pose)
    H, W = depth.shape
    if K_known is not None:
        sx_, sy_ = W / cw, H / ch
        K = np.array([[K_known[0, 0] * sx_, 0, (K_known[0, 2] - offset[0]) * sx_],
                      [0, K_known[1, 1] * sy_, (K_known[1, 2] - offset[1]) * sy_],
                      [0, 0, 1.0]])
    else:
        K = K_pred
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x = (u - K[0, 2]) / K[0, 0] * depth
    y = (v - K[1, 2]) / K[1, 1] * depth
    pts = np.stack([x, y, depth], -1).reshape(-1, 3).astype(np.float64)
    cf = conf.reshape(-1)
    pts[cf < np.percentile(cf, conf_pct)] = np.nan

    return dict(points=pts, pix=np.stack([u.ravel(), v.ravel()], 1), conf=cf,
                scale_xy=(W / cw, H / ch), offset_xy=offset, K_pred=K_pred, K_used=K, size=(H, W))


def mask_to_net(mask, rec):
    """Map a full-image pothole mask onto VGGT's network pixel grid (crop, then resize)."""
    Hr, Wr = rec["size"]
    sx, sy = rec["scale_xy"]
    ox, oy = rec["offset_xy"]
    x1, y1 = ox + int(round(Wr / sx)), oy + int(round(Hr / sy))
    m = mask[oy:y1, ox:x1].astype(np.uint8)
    return cv2.resize(m, (Wr, Hr), interpolation=cv2.INTER_NEAREST) > 0


def neighbour_indices(i: int, timestamps: list[int], before: int = 3, after: int = 3,
                      frame_us: int = 100_000) -> list[int]:
    """Reference frame first, then neighbours within the same stretch of video.

    Neighbours are chosen by time, not list position, so gaps between
    downloaded windows never pull in frames from a different place.
    frame_us: nominal frame spacing in microseconds (CARD: 10 Hz = 100 000).
    """
    t0 = timestamps[i]
    idx = [i]
    for j in range(max(0, i - before), min(len(timestamps), i + after + 1)):
        if j != i and abs(timestamps[j] - t0) <= (max(before, after) + 0.5) * frame_us:
            idx.append(j)
    return idx
