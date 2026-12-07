"""The time-to-collision (TTC) rule exactly as scored in the benchmark (extracted from fcw_lab.py).

Input: for each frame at 10 fps, the boxes [x1, y1, x2, y2] of the vehicles a detector found (in a picture `width` wide),
and the frame times in seconds. Output: a risk in [0, 1] per frame.
  ttc_series -> TTC per frame (-1 unknown, 999 not closing); ttc_risk -> sigmoid score; smooth -> 3-frame causal average.
"""
import math

import numpy as np

PATH_FRACTION = 0.18  # Lead vehicle: box centre within this share of the width from the middle.


class TTCEstimator:
    """TTC = 1 / slope of log(box height), least squares over the last 0.6 s of one vehicle, minus the fit's age.
    None = unknown, inf = not closing."""

    WINDOW, MIN_SPAN, MIN_SAMPLES = 0.6, 0.3, 4

    def __init__(self):
        self.samples = []

    def reset(self):
        self.samples = []

    def update(self, height, now):
        self.samples = [s for s in self.samples if now - s[0] <= self.WINDOW + 1e-6]
        if height is None or height <= 1:
            return None
        self.samples.append((now, math.log(height)))
        if len(self.samples) < self.MIN_SAMPLES or now - self.samples[0][0] < self.MIN_SPAN - 1e-6:
            return None
        ts = np.array([s[0] for s in self.samples])
        ys = np.array([s[1] for s in self.samples])
        mt, my = ts.mean(), ys.mean()
        den = ((ts - mt) ** 2).sum()
        if den < 1e-9:
            return None
        slope = ((ts - mt) * (ys - my)).sum() / den
        return max(0.05, 1 / slope - (now - mt)) if slope > 1e-3 else math.inf


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def lead_box(boxes, width):
    """The vehicle ahead: centre near the middle of the picture, the lowest box wins (nearest)."""
    best = None
    for b in boxes:
        if abs((b[0] + b[2]) / 2 - width / 2) <= PATH_FRACTION * width and (best is None or b[3] > best[3]):
            best = b
    return best


def ttc_series(boxes_per_frame, times, width):
    """TTC per frame from detections only (no tracker): the lead is the same vehicle while its box overlaps
    the previous lead's (IoU >= 0.3). Encoded as in the app's replay output: -1 unknown, 999 not closing."""
    estimator, previous, out = TTCEstimator(), None, []
    for boxes, t in zip(boxes_per_frame, times):
        lead = lead_box(boxes, width)
        if lead is not None and previous is not None and _iou(lead, previous) < 0.3:
            estimator.reset()
        value = estimator.update(None if lead is None else lead[3] - lead[1], t)
        if lead is not None:
            previous = lead
        out.append(-1.0 if value is None else 999.0 if math.isinf(value) else float(value))
    return out


def ttc_risk(ttc, warn=2.5, softness=0.5):
    """Score in [0, 1] from TTC, for ranking against the learned models."""
    ttc = np.asarray(ttc, dtype=np.float64)
    risk = 1 / (1 + np.exp(-(warn - np.clip(ttc, 0, 50)) / softness))
    return np.where((ttc < 0) | (ttc >= 999), 0.0, risk)


def smooth(scores, weights=(0.2, 0.3, 0.5)):
    """Average of the last three frames (latest counts most), applied causally."""
    s = np.asarray(scores, dtype=np.float64)
    out = s.copy()
    for i in range(len(s)):
        w = weights[-(i + 1):] if i < 2 else weights
        out[i] = np.dot(s[max(0, i - 2): i + 1], w) / sum(w)
    return out
