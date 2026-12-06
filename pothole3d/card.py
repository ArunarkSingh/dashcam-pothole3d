"""Loader for one CARD sequence (https://huggingface.co/CARD-Data).

Layout per sequence (from the dataset card):
  img/cam_1/<ts>.jpg                 left camera, distorted, named by microsecond timestamp
  agg_depth/cam_1/cam_1_<ts>.npz     key 'pts_cam': (N,3) LiDAR GT points in cam_1 frame
  labels/*.txt                       YOLO boxes, one file per camera image
  export/output.laz.trajectory.json  'camera_infos' with fx, fy, cx, cy, dist_coeffs

Run scripts/inspect_card.py first. If a file name pattern differs from what is
assumed here, adjust the small _label_path / _depth_path helpers.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Intrinsics:
    K: np.ndarray
    dist: np.ndarray
    width: int
    height: int


def _find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def _pose7_to_T(p) -> np.ndarray:
    """[x, y, z, qw, qx, qy, qz] -> 4x4 transform."""
    x, y, z, qw, qx, qy, qz = p
    q = np.array([qw, qx, qy, qz], float)
    qw, qx, qy, qz = q / np.linalg.norm(q)
    R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                  [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                  [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, (x, y, z)
    return T


def _ts(p: Path) -> int:
    """'cam_1_100001863.jpg' -> 100001863 (microseconds from sequence start)."""
    return int(p.stem.rsplit("_", 1)[-1])


class CardSequence:
    def __init__(self, root: str | Path, cam: str = "cam_1"):
        self.root = Path(root)
        self.cam = cam
        self.img_dir = self.root / "img" / cam
        self.images = sorted(self.img_dir.glob("*.jpg"), key=_ts)
        if not self.images:
            raise FileNotFoundError(f"no images in {self.img_dir}")
        self.timestamps = [_ts(p) for p in self.images]
        self._labels = self._index_labels()
        self.intr = self._load_intrinsics()

    # ---------- files ----------
    def _index_labels(self) -> dict[int, Path]:
        out = {}
        ld = self.root / "labels"
        if not ld.exists():
            return out
        for p in ld.glob(f"{self.cam}_*.txt"):
            out[_ts(p)] = p
        return out

    def _depth_path(self, ts: int) -> Path:
        return self.root / "agg_depth" / self.cam / f"{self.cam}_{ts}.npz"

    def _load_intrinsics(self) -> Intrinsics:
        cands = list((self.root / "export").glob("*trajectory*.json"))
        if not cands:
            raise FileNotFoundError("no *trajectory*.json in export/")
        data = json.loads(cands[0].read_text())
        infos = _find_key(data, "camera_infos")
        info = None
        if isinstance(infos, dict):
            info = infos.get(self.cam) or next(
                (v for k, v in infos.items() if self.cam in k), None)
        elif isinstance(infos, list):
            info = next((v for v in infos if self.cam in json.dumps(v)[:200]), None)
        if info is None:
            raise KeyError(f"could not find intrinsics for {self.cam}; inspect the json")
        K = np.array([[info["fx"], 0, info["cx"]], [0, info["fy"], info["cy"]], [0, 0, 1.0]])
        dist = np.array(info.get("dist_coeffs", [0, 0, 0, 0, 0]), float)
        w = int(info.get("width", info.get("image_width", 0)))
        h = int(info.get("height", info.get("image_height", 0)))
        return Intrinsics(K, dist, w, h)

    # ---------- data ----------
    def __len__(self):
        return len(self.images)

    def index_of(self, ts: int) -> int:
        return self.timestamps.index(ts)

    def image(self, i: int, undistort: bool = True) -> np.ndarray:
        img = cv2.imread(str(self.images[i]))
        if undistort:
            img = cv2.undistort(img, self.intr.K, self.intr.dist)
        return img

    def boxes(self, i: int, cls: int | None = None) -> list[tuple[int, tuple]]:
        """YOLO labels as (class, (x0,y0,x1,y1)) in pixels of the undistorted image.

        Note: labels are drawn on the distorted image. Box corners are mapped
        through the undistortion, which is accurate for boxes away from the
        image border.
        """
        p = self._labels.get(self.timestamps[i])
        if p is None:
            return []
        if self.intr.width:
            W, H = self.intr.width, self.intr.height
        else:
            H, W = cv2.imread(str(self.images[i])).shape[:2]
        out = []
        for line in p.read_text().split("\n"):
            parts = line.split()
            if len(parts) < 5:
                continue
            c = int(float(parts[0]))
            if cls is not None and c != cls:
                continue
            xc, yc, bw, bh = map(float, parts[1:5])
            corners = np.array([[(xc - bw / 2) * W, (yc - bh / 2) * H],
                                [(xc + bw / 2) * W, (yc - bh / 2) * H],
                                [(xc - bw / 2) * W, (yc + bh / 2) * H],
                                [(xc + bw / 2) * W, (yc + bh / 2) * H]], np.float32)
            und = cv2.undistortPoints(corners[:, None], self.intr.K, self.intr.dist,
                                      P=self.intr.K).reshape(-1, 2)
            out.append((c, (*und.min(0), *und.max(0))))
        return out

    def gt_points(self, i: int) -> np.ndarray | None:
        p = self._depth_path(self.timestamps[i])
        if not p.exists():
            return None
        return np.load(p)["pts_cam"].astype(np.float64)

    def project(self, pts: np.ndarray) -> np.ndarray:
        """Pinhole projection into the undistorted image."""
        K = self.intr.K
        z = pts[:, 2]
        return np.stack([K[0, 0] * pts[:, 0] / z + K[0, 2],
                         K[1, 1] * pts[:, 1] / z + K[1, 2]], 1)

    # ---------- vehicle trajectory (LiDAR-inertial odometry) ----------
    def _load_traj(self):
        if getattr(self, "_traj", None) is not None:
            return
        data = json.loads(next((self.root / "export").glob("*trajectory*.json")).read_text())
        tp = data["trajectory_poses"]
        self._traj_t = np.array([p[0] for p in tp], np.float64)
        self._traj_p = np.array([p[1] for p in tp], np.float64)     # x y z qw qx qy qz
        info = data["camera_infos"][self.cam]
        self._t_off = float(info.get("timestamp_offset", 0)) * float(info.get("timestamp_scale", 1.0))
        self._T_cam_rig = _pose7_to_T(data["sensor_to_trajectory_poses"][self.cam])
        self._traj = True

    def cam_to_world(self, i: int) -> np.ndarray:
        """4x4 camera-to-world transform at image i, from the vehicle trajectory."""
        return self.cam_to_world_ts(self.timestamps[i])

    def cam_to_world_ts(self, ts: int) -> np.ndarray:
        """4x4 camera-to-world transform at an image timestamp (microseconds)."""
        self._load_traj()
        t = ts + self._t_off
        k = int(np.clip(np.searchsorted(self._traj_t, t), 1, len(self._traj_t) - 1))
        t0, t1 = self._traj_t[k - 1], self._traj_t[k]
        w = 0.0 if t1 == t0 else float(np.clip((t - t0) / (t1 - t0), 0, 1))
        p = (1 - w) * self._traj_p[k - 1] + w * self._traj_p[k]   # poses are 3 ms apart: linear is fine
        return _pose7_to_T(p) @ self._T_cam_rig

    def relative_pose(self, i: int, j: int):
        """R, t with X_j = R X_i + t (camera i coordinates to camera j coordinates), metres."""
        Ti, Tj = self.cam_to_world(i), self.cam_to_world(j)
        T = np.linalg.inv(Tj) @ Ti
        return T[:3, :3], T[:3, 3]

    def label_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for p in self._labels.values():
            for line in p.read_text().split("\n"):
                if line.strip():
                    c = int(float(line.split()[0]))
                    counts[c] = counts.get(c, 0) + 1
        return counts
