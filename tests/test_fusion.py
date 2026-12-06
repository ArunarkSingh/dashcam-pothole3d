import numpy as np

from pothole3d.fusion import choose, choose_row


def test_confident_sweep_that_agrees_is_measured():
    c = choose(0.041, 0.21, 0.99, 0.035, 0.25)
    assert c.method == "sweep" and c.confidence == "measured" and c.depth_m == 0.041


def test_confident_sweep_that_disagrees_is_downgraded_not_swapped():
    c = choose(0.064, 0.05, 0.91, 0.039, 0.07)      # CARD parking lot pothole 11
    assert c.method == "sweep" and c.confidence == "estimated" and c.depth_m == 0.064


def test_weak_sweep_uses_vggt():
    c = choose(0.06, 0.3, 0.07, 0.04, 0.2)
    assert c.method == "vggt" and c.confidence == "estimated"


def test_weak_sweep_without_vggt_is_low_confidence():
    c = choose(0.050, 0.13, 0.18, np.nan, np.nan)    # CARD rural pothole 7
    assert c.method == "sweep" and c.confidence == "low"


def test_nothing():
    c = choose(None, None, None, None, None)
    assert c.confidence == "none" and np.isnan(c.depth_m)


def test_choose_row_handles_missing_columns():
    c = choose_row({"sweep_depth_m": 0.04, "sweep_area_m2": 0.1, "sweep_valid": 0.98})
    assert c.confidence == "measured"
