import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src" / "fcw"))
"""Checks the TTC maths on synthetic approaches (no video or model needed).

A car of real height 1.5 m seen by a camera with focal f has image height
h = f * 1.5 / d. Closing at v m/s from d0, the true TTC at time t is
(d0 - v t) / v.
"""
import math
from collections import deque

from ttc import fit_inverse_ttc, risk_from_ttc


def approach(d0, v, fps=30, seconds=0.6, f=800, noise=0.0, seed=1):
    import random
    rnd = random.Random(seed)
    q = deque()
    for k in range(int(seconds * fps) + 1):
        t = k / fps
        h = f * 1.5 / (d0 - v * t)
        h *= 1 + rnd.uniform(-noise, noise)
        q.append((t, math.log(h)))
    true_ttc = (d0 - v * seconds) / v
    return q, true_ttc


def test_exact():
    for d0, v in [(20, 10), (40, 8), (12, 6), (60, 25)]:
        q, true = approach(d0, v)
        est = 1 / fit_inverse_ttc(q)
        # The fit gives the TTC at the middle of the window; allow half a window.
        assert abs(est - true) < 0.35, (d0, v, est, true)


def test_receding_is_not_a_risk():
    q, _ = approach(20, -5)
    assert fit_inverse_ttc(q) < 0
    assert risk_from_ttc(None) == 0.0


def test_noise_tolerance():
    # 2% box-height jitter, a realistic tracker level: still within 0.6 s at TTC ~2 s.
    q, true = approach(22, 10, noise=0.02)
    est = 1 / fit_inverse_ttc(q)
    assert abs(est - true) < 0.6, (est, true)


def test_risk_threshold():
    assert risk_from_ttc(1.0) > 0.9
    assert risk_from_ttc(2.5) == 0.5
    assert risk_from_ttc(5.0) < 0.01


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
