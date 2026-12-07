import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src" / "fcw"))
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tests"))
import test_ttc, test_ttc_rule
for mod in (test_ttc, test_ttc_rule):
    for name in sorted(dir(mod)):
        if name.startswith("test_"):
            getattr(mod, name)(); print("PASS", mod.__name__, name)
from ttc_rule import ttc_series, ttc_risk, smooth
# synthetic approach: a car 20 m ahead closing at 10 m/s, focal 800 px, real height 1.5 m, 10 fps
boxes, times = [], [k / 10 for k in range(18)]
for t in times:
    h = 800 * 1.5 / (20 - 10 * t); boxes.append([[320 - h / 2, 300 - h, 320 + h / 2, 300]])
ttc = ttc_series(boxes, times, 640); risk = smooth(ttc_risk(ttc))
print("ttc  ", np.round(ttc, 2)); print("risk ", np.round(risk, 2))
assert risk[-1] > 0.9 and ttc[-1] < 1.0
print("smoke OK")
