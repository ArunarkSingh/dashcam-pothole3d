"""Pothole masks on disk: one PNG per pothole per frame, white = pothole.

File name: <image file stem>__p<pothole id, 2 digits>.png, the same size as
the image. Any source can write these: a production segmentation model, SAM 2,
or hand labels. Masks must be in the same pixel frame as the images the
pipeline measures (on CARD: the undistorted frames).
"""
from pathlib import Path

import cv2
import numpy as np


def mask_file(mask_dir, image_stem, pid):
    return Path(mask_dir) / f"{image_stem}__p{int(pid):02d}.png"


def load_mask(mask_dir, image_stem, pid, shape=None):
    """Bool mask, or None if there is no file for this pothole in this frame."""
    f = mask_file(mask_dir, image_stem, pid)
    if not f.exists():
        return None
    m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if shape is not None and m.shape != tuple(shape[:2]):
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m > 127


def save_mask(mask_dir, image_stem, pid, mask):
    f = mask_file(mask_dir, image_stem, pid)
    f.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(f), mask.astype(np.uint8) * 255)
    return f
