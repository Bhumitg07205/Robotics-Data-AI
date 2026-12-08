# Egocentric Video QC

Automated quality control checker for first-person kitchen manipulation clips and action annotations (`egoqc_takehome_v1`).

## Setup

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install --python .venv/Scripts/python.exe -e .
```

## Reproduce Outputs (Single Command)

Run the checker end-to-end on the 80 evaluation clips to generate `predictions.csv` and `label_flags.csv` in the repository root:

```bash
.venv/Scripts/python -m egoqc --data-dir egoqc_takehome_v1 --out-dir . --split eval
```

Run and score against the 40 development clips (`dev_quality_key.csv`):

```bash
.venv/Scripts/python -m egoqc --data-dir egoqc_takehome_v1 --out-dir outputs --split dev --eval-dev
```

Run unit tests:

```bash
.venv/Scripts/python -m pytest -v
```

## Pipeline Structure

- `egoqc/video_checks.py` — PyAV container/stream checks (`broken_file`: decode errors, truncated stream/duration, rotation/dimension mismatch, PTS timing jitter), frozen-frame & dropped-frame impulse/flow detection (`dropped_or_frozen_frames`), luminance exposure checks (`dark`), and scale-invariant fine-vs-coarse edge sharpness (`motion_blur`).
- `egoqc/hand_checks.py` — MediaPipe `HandLandmarker` sampled hand visibility with brief-occlusion gap smoothing (`hands_not_visible`).
- `egoqc/label_checks.py` — `ViT-B-16-SigLIP` zero-shot video-text alignment + temporal structure checks (`no_task`, `sparse_activity`, `labels_from_other_clip`, `invented_action`, `wrong_verb`, `wrong_timing`, `missing_action`). Never reads `polygons/`.
- `egoqc/scoring.py` — Verdict precedence aggregation and rubric cost/F1 evaluation.
- `egoqc/cli.py` — End-to-end three-phase orchestrator (`python -m egoqc`).
- `WRITEUP.md` — Design choices, dev metrics, rejected alternatives, failure analyses, and 10,000-hour scaling plan.
