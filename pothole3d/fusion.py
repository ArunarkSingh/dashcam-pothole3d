"""Choose the depth for a pothole from the plane sweep and VGGT, with a confidence label.

Rule (in this order):
  1. sweep matched enough pixels AND (no VGGT, or the two agree within agree_cm)
       -> sweep depth, confidence "measured"
  2. sweep matched enough pixels but VGGT disagrees by more than agree_cm
       -> sweep depth, confidence "estimated" (one of the two is wrong; keep the
          sweep's value but widen the error bar)
  3. sweep did not match enough pixels, VGGT available
       -> VGGT depth, confidence "estimated"
  4. only a weak sweep is available
       -> sweep depth, confidence "low"
  5. nothing usable -> NaN, confidence "none"

Why rule 2 keeps the sweep: on the two original roads, swapping to VGGT on
disagreement fixed one confident sweep failure, but on five new roads it
swapped two good sweeps for VGGT values 2 to 4 cm too shallow. Keeping the
sweep and lowering the label gave the same "measured" accuracy and fewer
errors over 2 cm across all seven roads (6 vs 7 of 40).
"""
from dataclasses import dataclass

import numpy as np

MATCH_THR = 0.5      # fraction of sweep pixels that matched confidently
AGREE_CM = 2.0       # largest sweep vs VGGT depth gap still treated as agreement


@dataclass
class Choice:
    depth_m: float
    area_m2: float
    method: str          # "sweep", "vggt" or "-"
    confidence: str      # "measured", "estimated", "low" or "none"
    reason: str


def _ok(x):
    return x is not None and np.isfinite(x) and x > 0


def choose(sweep_depth, sweep_area, sweep_valid, vggt_depth, vggt_area,
           match_thr=MATCH_THR, agree_cm=AGREE_CM):
    has_sweep = _ok(sweep_depth)
    has_vggt = _ok(vggt_depth)
    confident = has_sweep and sweep_valid is not None and np.isfinite(sweep_valid) and sweep_valid >= match_thr
    if confident:
        if not has_vggt:
            return Choice(sweep_depth, sweep_area, "sweep", "measured", "sweep confident, no VGGT to check")
        gap = abs(sweep_depth - vggt_depth) * 100
        if gap <= agree_cm:
            return Choice(sweep_depth, sweep_area, "sweep", "measured", f"sweep confident, VGGT agrees ({gap:.1f} cm)")
        return Choice(sweep_depth, sweep_area, "sweep", "estimated", f"sweep confident but VGGT differs by {gap:.1f} cm")
    if has_vggt:
        return Choice(vggt_depth, vggt_area, "vggt", "estimated", "sweep matched too few pixels")
    if has_sweep:
        return Choice(sweep_depth, sweep_area, "sweep", "low", "weak sweep only, VGGT failed")
    return Choice(np.nan, np.nan, "-", "none", "no measurement")


def choose_row(row, match_thr=MATCH_THR, agree_cm=AGREE_CM):
    """Same as choose(), reading the columns written by eval_potholes.py."""
    g = lambda k: (float(row[k]) if k in row and row[k] is not None and row[k] == row[k] else None)
    return choose(g("sweep_depth_m"), g("sweep_area_m2"), g("sweep_valid"),
                  g("vggt_depth_m"), g("vggt_area_m2"), match_thr, agree_cm)
