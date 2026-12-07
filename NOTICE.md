# Third-party code, models and data

Our code (MIT, see LICENSE) is our own implementation from papers and write-ups. Licences marked (unverified) were not checked against the upstream text.

## Code and models built on
- No third-party code. `src/fcw/ttc.py` imports Ultralytics YOLO (AGPL-3.0 (unverified)) only for the video tool; no weights are included.

## Data
- **Nexar Dashcam Collision Prediction dataset**, Nexar Open Data License. Required citation:
  Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction
  The clips in `media/clips/` are excerpts of at most 10 s each (from the dataset's training videos, in our held-out split), shown with this model's saved outputs. They remain Nexar's.
