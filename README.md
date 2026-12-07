# Time-to-collision rule

A hand-written collision warning with no learning: find the vehicle straight ahead, watch how fast its box grows in the picture, and turn that into a time to collision (TTC). On the official Nexar test it scores AP 0.593 / AUC 0.591, close to chance, and it is the floor that every learned model in [dashcam-collision-model-zoo](../dashcam-collision-model-zoo/) is compared with. Once a detector has given boxes it costs almost nothing per frame, which is why it was the first rule used in a phone app.

## Demo

<!-- inline-videos -->
**Demo video** ([full-quality file](media/demo.mp4))

https://github.com/user-attachments/assets/5eb00bf0-123f-44f9-89bc-af1d410b81ea


[Demo video, mp4](media/demo.mp4). Left: a Nexar clip (10 s). Right: this model's saved risk over time, its warning level (yellow line, 0.000) and danger level (red line, 0.790), the annotator's alert time and the marked collision. Only saved model outputs are drawn (`demo_data/clips.json`); nothing is predicted when you render. Re-render with `python scripts/render_demo.py --out media/demo.mp4`.

| Clip | Kind | Marked | First time at or above the warning level | Peak risk |
|---|---|---|---|---|
| 00665 | collision | collision marked at 8.0 s | 4.29 s | 0.35 |
| 01333 | normal driving | no collision | 0.43 s | 0.98 |
| 00546 | collision | collision marked at 8.0 s | 0.00 s | 0.97 |

These three clips come from our held-out split of Nexar's training videos (fixed seed, not hand-picked), not from the official test. Three clips illustrate behaviour; they are not a measurement. The warning and danger levels come from the comparison site's data file (`thresholds`, computed over 1,344 clips); how they were chosen is not documented in the source files, so treat them as illustrative (unverified). Clips are Nexar's, see NOTICE.md.

## Results

Official Nexar test, 1,344 clips, half ending just before a collision. One training run per model [1][2]. This model in bold; the other rows are the models of [dashcam-collision-model-zoo](../dashcam-collision-model-zoo/), which has the full comparison and the interactive site.

| Rank | System | Params | Public mAP | Private mAP | All AP | All AUC | False alarms at 80% recall |
|---|---|---|---|---|---|---|---|
| 1 | BADAS-Open (V-JEPA 2 ViT-L), run by us | 331.6 M | 0.908 | 0.900 | 0.903 | 0.906 | 15.9% |
| 2 | ViT-S student distilled from BADAS-Open (ours) | 21.9 M | 0.893 | 0.886 | 0.891 | 0.903 | 15.2% |
| 3 | Two-frame (3rd place) + time horizons (ours) | 22.6 M | 0.878 | 0.885 | 0.882 | 0.880 | 19.6% |
| 4 | Two-frame, yes/no labels (ours) | 22.6 M | 0.855 | 0.879 | 0.868 | 0.878 | 18.5% |
| 5 | ViT-S, no teacher (ours) | 21.9 M | 0.848 | 0.855 | 0.857 | 0.867 | 23.5% |
| 6 | Two-frame features + GRU (ours) | 23.6 M | 0.823 | 0.853 | 0.844 | 0.863 | 22.5% |
| 7 | Two-frame + RiskProp (ours) | 22.6 M | 0.805 | 0.816 | 0.819 | 0.812 | 31.1% |
| 8 | X3D-S video network (ours) | 3.0 M | 0.709 | 0.809 | 0.771 | 0.775 | 41.8% |
| 9 | Naive: one frame (baseline) | 11.2 M | 0.737 | 0.750 | 0.740 | 0.770 | 40.2% |
| **10** | **Time-to-collision rule** | **none** | **0.612** | **0.604** | **0.593** | **0.591** | **100%** |

Public and private mAP follow Nexar's own grouping; the 'All' columns pool every clip. Parameter counts and the false-alarm column are from [1].

Sources (paths in the private research repo these were extracted from):
1. `docs/BENCHMARK.md`, section 'Current result' (official Nexar test, 1,344 clips; one training run per model).
2. `webui/data/models.js` (the comparison site's per-model official numbers; every number for this model matches [1]).

## What worked / what failed

- Nothing about the score: AP 0.593 and AUC 0.591 on 1,344 official clips, with 100% false alarms at 80% recall, so it has no useful operating point on this test [1].
- It does fire on some collision clips (clip 00665 at 4.3 s, 3.7 s before the marked collision, in the saved output) and is easy to explain.
- It fails on normal driving: on the normal clip 01333 it warns at 0.43 s (peak 0.98). It cannot tell 'closing, but safe' from 'about to crash'.
- It sees only a vehicle in the centre band. A cut-in from the side, or an object that is not detected as a vehicle, gives no TTC at all.

## How it works

```mermaid
flowchart LR
    F[frame at 10 fps] --> D[vehicle detector boxes]
    D --> L[lead = box near the picture centre, lowest on screen]
    L --> H[box height h per frame]
    H --> S[least-squares slope of log h over the last 0.6 s]
    S --> T["TTC = 1 / slope"]
    T --> R["risk = sigmoid((2.5 s - TTC) / 0.5)"]
    R --> M[average of the last 3 frames]
```

- `src/fcw/ttc_rule.py` is the rule as scored in the benchmark. For an object of fixed size the image height h is proportional to 1/distance, so d(log h)/dt = 1/TTC; neither focal length nor object size is needed. `TTCEstimator` fits a least-squares slope of log(box height) over the last 0.6 s of one vehicle (at least 4 samples spanning 0.3 s) and returns `1/slope` minus the age of the fit; `inf` means not closing, `None` unknown.
- The lead vehicle (`lead_box`) is the box whose centre lies within 18% of the picture width from the middle and whose bottom edge is lowest. A new lead (IoU below 0.3 with the previous one) resets the estimator (`ttc_series`).
- `ttc_risk` maps TTC to [0, 1] with a sigmoid centred at 2.5 s (softness 0.5 s); unknown or not-closing gives 0. `smooth` averages the last three frames (weights 0.2 / 0.3 / 0.5), the smoothing every system in the benchmark gets.
- In the benchmark the boxes came from YOLOv8m-seg on frames at 10 fps (COCO car, truck, bus, motorcycle, bicycle; confidence 0.25).
- `src/fcw/ttc.py` is the earlier video-level prototype of the same idea (a BDD100K-trained YOLO plus ByteTrack, writes a CSV per video). It is a different implementation (tracker ids, a path band that narrows toward the horizon) and is **not** the one scored in the table; its weights are not included.

## How to train

No training: nothing is fitted. The two constants (2.5 s warning TTC, 0.5 s softness) were set by hand. The benchmark scored the rule on the same frames as the learned models.

## How to run

Commands below were run from a clean shell with Python 3.11 in a virtual environment that already had torch 2.15.0, numpy 2.4.6, opencv 5.1.0 and timm 1.0.31 (versions as in `requirements.txt`); nothing was downloaded for the check. Commands marked (unverified) were not run.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/smoke.py                              # unit tests + a synthetic approach, no data or weights
python scripts/render_demo.py --out media/demo.mp4   # re-render the demo from the saved outputs
# on your own detections (boxes per frame as [x1, y1, x2, y2], times in seconds):
python - <<'EOF'
import sys; sys.path.insert(0, "src/fcw")
from ttc_rule import ttc_series, ttc_risk, smooth
boxes = [[[300 + k, 200, 340 + 3 * k, 230 + 2 * k]] for k in range(20)]   # one lead that grows
print(smooth(ttc_risk(ttc_series(boxes, [k / 10 for k in range(20)], 640))).round(2))
EOF
# video tool with a tracker (needs your own detector weights): python src/fcw/ttc.py VIDEO --model YOUR_YOLO.pt --out runs/out.csv
```

## Checkpoints

None needed: the rule has no weights.

## Data and licences

Nexar Dashcam Collision Prediction dataset (Nexar Open Data License; citation in NOTICE.md). Other third-party code and models are listed in NOTICE.md. Our code is MIT (LICENSE).

## Limitations

- It is a baseline: AP 0.593 / AUC 0.591 ranks official clips barely better than chance.
- It needs a detector and assumes the vehicle ahead is in the centre band; side cut-ins, pedestrians or undetected objects give no signal.
- Box growth mixes closing speed with detector jitter. The unit tests allow 0.35 s error on clean boxes and 0.6 s at 2% box noise, large against a 2.5 s warning level.
- The 2.5 s / 0.5 s constants were not fitted to data.
- The unit tests are synthetic geometry: they show the maths is right, not that the rule is useful.

## Citation of work built on

- Time to collision from the growth of an object's image is classical (D. N. Lee, 'A theory of visual control of braking based on information about time-to-collision', Perception, 1976); the code is our own implementation.
- Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction
