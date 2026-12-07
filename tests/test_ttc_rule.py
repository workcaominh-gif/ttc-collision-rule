"""Unit tests of src/fcw/ttc_rule.py on synthetic geometry (no video, detector or weights)."""
import math, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src" / "fcw"))
import numpy as np
from ttc_rule import TTCEstimator, lead_box, ttc_series, ttc_risk, smooth


def box(cx, h, bottom=300, ratio=1.0):
    return [cx - h * ratio / 2, bottom - h, cx + h * ratio / 2, bottom]


def approach(d0, v, seconds=1.5, fps=10, f=800, real_h=1.5):
    times = [k / fps for k in range(int(seconds * fps))]
    return times, [[box(320, f * real_h / (d0 - v * t))] for t in times], [(d0 - v * t) / v for t in times]


def test_closing_vehicle_gives_right_ttc():
    for d0, v in [(30, 10), (50, 15), (25, 8)]:
        times, boxes, true = approach(d0, v)
        ttc = ttc_series(boxes, times, 640)
        assert ttc[2] == -1.0, "needs 4 samples spanning 0.3 s first"
        assert abs(ttc[-1] - true[-1]) < 0.4, (d0, v, ttc[-1], true[-1])


def test_receding_vehicle_is_not_closing():
    times, boxes, _ = approach(20, -5)
    ttc = ttc_series(boxes, times, 640)
    assert ttc[-1] == 999.0 and ttc_risk(ttc)[-1] == 0.0


def test_unknown_gives_zero_risk():
    assert ttc_risk([-1.0, 999.0]).tolist() == [0.0, 0.0]


def test_risk_levels():
    r = ttc_risk([1.0, 2.5, 5.0])
    assert r[0] > 0.9 and abs(r[1] - 0.5) < 1e-9 and r[2] < 0.01


def test_lead_is_lowest_box_near_the_centre():
    far, near, side = box(320, 40, bottom=220), box(330, 90, bottom=300), box(600, 150, bottom=340)
    assert lead_box([far, near, side], 640) == near
    assert lead_box([side], 640) is None


def test_new_lead_resets_the_estimate():
    times = [k / 10 for k in range(12)]
    boxes = [[box(320, 60 + 6 * k)] for k in range(6)] + [[box(340, 200 + 20 * k, bottom=330)] for k in range(6)]
    ttc = ttc_series(boxes, times, 640)
    assert ttc[6] == -1.0  # a different vehicle: the fit starts again


def test_smooth_is_causal_and_keeps_constants():
    s = smooth([0.0, 0.0, 1.0, 0.0])
    assert s[0] == 0.0 and abs(s[2] - 0.5) < 1e-9 and abs(s[3] - 0.3) < 1e-9
    assert np.allclose(smooth([0.4] * 5), 0.4)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
