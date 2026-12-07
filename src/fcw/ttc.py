"""
Forward collision warning prototype: time-to-collision (TTC) from how fast the
lead vehicle's box grows.

Why box growth: for an object of fixed real size, image height h is
proportional to 1/distance, so TTC = h / (dh/dt) with no focal length or
real height needed. That makes it independent of the app's distance
calibration (focal 800 default, uncalibrated dashcams).

Pipeline per frame:
  1. BDD100K YOLO (same checkpoints as the phone app) + ByteTrack ids.
  2. Lead = the road user in our path: box bottom-centre within a central
     band that narrows toward the horizon, lowest on screen wins (closest).
  3. TTC from a least-squares fit of log(h) over the last `window` seconds:
     d log h / dt = 1 / TTC  (positive when closing).
  4. Risk score in [0, 1] = sigmoid((ttc_warn - TTC) / softness), 0 when
     the lead is not closing.

Usage:
  .venv/bin/python ttc.py VIDEO [--out runs/NAME.csv] [--model PATH] [--show]
Writes one row per frame: t, lead track id, class, box height, TTC, risk.
"""
import argparse
import csv
import math
import os
from collections import defaultdict, deque

import cv2
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "BDD100K-yolo26n.pt")  # not included: pass --model with your own detector weights
ROAD_USERS = {"car", "truck", "bus", "motor", "motorcycle", "bike", "bicycle", "rider", "person", "pedestrian"}


def lead_index(boxes, names, W, H, path_frac=0.18):
    """Pick the lead: bottom-centre inside a path band around the image
    centre (wider near the bottom of the frame), lowest bottom edge wins."""
    best, best_bottom = None, -1.0
    for i, (x1, y1, x2, y2, cls) in enumerate(boxes):
        if names[int(cls)] not in ROAD_USERS:
            continue
        cx, bottom = (x1 + x2) / 2, y2
        if bottom < H * 0.45:  # above the horizon band: too far to matter
            continue
        depth = (bottom - H * 0.45) / (H * 0.55)  # 0 at horizon, 1 at bottom
        half = W * (0.04 + path_frac * depth)
        if abs(cx - W / 2) > half:
            continue
        if bottom > best_bottom:
            best, best_bottom = i, bottom
    return best


def fit_inverse_ttc(samples):
    """samples: deque of (t, log h). Returns slope d(log h)/dt or None."""
    n = len(samples)
    if n < 4:
        return None
    mt = sum(t for t, _ in samples) / n
    ml = sum(v for _, v in samples) / n
    num = sum((t - mt) * (v - ml) for t, v in samples)
    den = sum((t - mt) ** 2 for t, _ in samples)
    return num / den if den > 1e-9 else None


def risk_from_ttc(ttc, ttc_warn=2.5, softness=0.5):
    if ttc is None or ttc <= 0 or math.isinf(ttc):
        return 0.0
    return 1 / (1 + math.exp(-(ttc_warn - ttc) / softness))


def run(video, model_path, out_csv, window=0.6, show=False, stride=1):
    model = YOLO(model_path)
    names = model.names
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    history = defaultdict(lambda: deque())
    rows = []
    frame_i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_i % stride:
            frame_i += 1
            continue
        t = frame_i / fps
        H, W = frame.shape[:2]
        res = model.track(frame, persist=True, verbose=False, conf=0.25, tracker="bytetrack.yaml")[0]
        lead = ttc = None
        cls_name, h = "", 0.0
        if res.boxes is not None and res.boxes.id is not None:
            xyxy = res.boxes.xyxy.tolist()
            ids = res.boxes.id.int().tolist()
            cls = res.boxes.cls.tolist()
            for (x1, y1, x2, y2), tid in zip(xyxy, ids):
                q = history[tid]
                q.append((t, math.log(max(y2 - y1, 1.0))))
                while q and t - q[0][0] > window:
                    q.popleft()
            i = lead_index([(*b, c) for b, c in zip(xyxy, cls)], names, W, H)
            if i is not None:
                lead = ids[i]
                cls_name = names[int(cls[i])]
                h = xyxy[i][3] - xyxy[i][1]
                slope = fit_inverse_ttc(history[lead])
                if slope and slope > 1e-3:
                    ttc = 1 / slope
        risk = risk_from_ttc(ttc)
        rows.append({"t": round(t, 3), "lead": lead if lead is not None else "", "cls": cls_name,
                     "h": round(h, 1), "ttc": round(ttc, 3) if ttc else "", "risk": round(risk, 4)})
        if show:
            vis = res.plot()
            label = f"TTC {ttc:.1f}s" if ttc else "TTC -"
            cv2.putText(vis, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                        (0, 0, 255) if risk > 0.5 else (0, 255, 0), 3)
            cv2.imshow("fcw", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        frame_i += 1
    cap.release()
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t", "lead", "cls", "h", "ttc", "risk"])
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--window", type=float, default=0.6, help="seconds of box history for the TTC fit")
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    out = a.out or os.path.join(HERE, "runs", os.path.splitext(os.path.basename(a.video))[0] + ".csv")
    rows = run(a.video, a.model, out, a.window, a.show, a.stride)
    peak = max(rows, key=lambda r: r["risk"]) if rows else None
    print(f"{len(rows)} frames → {out}" + (f"; peak risk {peak['risk']} at {peak['t']} s (TTC {peak['ttc']})" if peak else ""))
