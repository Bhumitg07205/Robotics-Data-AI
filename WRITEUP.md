# Egocentric Video QC: Design Write-Up

## 1. System Overview & Design Choices

The checker (`egoqc`) runs as a three-stage cascaded funnel from a single command (`python -m egoqc --data-dir egoqc_takehome_v1 --out-dir . --split eval`), never reading `polygons/` and never relying on kitchen IDs so it generalizes to unseen evaluation kitchens (`k02`, `k04`, `k16`).

### Stage 1: Technical Video Checks (`egoqc/video_checks.py`)
1. **Broken files (`broken_file`)**: Using `PyAV` packet/frame demuxing, we verify stream existence, decode error count (`== 0`), stored dimensions vs `metadata.csv` (`854x480`), non-zero rotation metadata/`DISPLAYMATRIX`, decoded frame & PTS duration completeness (`>= 90%` of expected), and frame timing regularity (PTS interval coefficient of variation `<= 0.08` and `<= 5%` intervals deviating `> 15%` from `1/fps`). On dev, this isolates `c_17fc` (`dt_cv=0.564`, `bad_frac=1.00`) while all other 39 dev clips have `dt_cv=0.000`.
2. **Dropped or frozen frames (`dropped_or_frozen_frames`)**:
   - *Frozen frames*: Longest run of near-zero consecutive pixel change (`MAD < 0.08` on `214x120` luma). Thresholding at `< 0.08` separates true duplicated frames (`c_1dca`: 20 frames; `c_95b9`: 18 frames) from static camera scenes (`c_8f82` pointing at the floor has sensor/compression noise `MAD >= 0.05` with 0 runs `< 0.08`). Runs `>= 15` fail; `7..14` go to review.
   - *Dropped frames*: A dropped-frame cut produces an isolated 1-frame impulse (`MAD[t] / max(MAD[t-1], MAD[t+1], 1.5) >= 4.4`, `MAD >= 18.0`, and `frac(|diff|>40)` ratio `>= 18.0` over a 21-frame rolling median), unlike natural head turns which ramp smoothly and blur. On candidate jumps we run local Farneback optical flow: large jumps (`flow_p90 >= 7.2` and `ratio >= 9.5`, e.g., `c_5516` missing 21 frames with `flow_p90=9.5`) fail, while small jumps (`c_4621` missing 5 frames with `flow_p90=5.1`) go to review.
3. **Darkness (`dark`)**: 5-frame median-smoothed `luma_mean` and `luma_p90`. Sustained stretches `< 42` mean / `< 75` p90 for `>= 3.5 s` fail (`c_327e`: `7.64 s`); `< 50` mean / `< 90` p90 for `>= 1.5 s` go to review. Dim-but-clear clips (`c_0857` with `luma_p50=68.4, luma_p90_min=111`) pass cleanly.
4. **Motion blur (`motion_blur`)**: Raw Laplacian variance fails on smooth kitchen walls/counters (`c_8586`, `c_6694`). Instead, we measure **fine-vs-coarse edge gradient drop** (`ebr`): on the top 10% strongest Sobel gradient pixels (`854x480` strided `2x2`), we compute `(grad_orig - grad_gauss9x9) / grad_orig`. When the whole scene smears, sharp edges flatten (`ebr < 0.45`). Stretches `>= 2.5 s` (or `>= 85%` of clip with median `ebr < 0.42`) fail (`c_327e`, `c_47d0`, `c_c363`); stretches `>= 0.95 s` go to review (`c_383e`, `c_88ca`, `c_9f4d`, `c_adaf`, `c_d6c1`).

### Stage 2: Hand Visibility (`egoqc/hand_checks.py`)
We run MediaPipe `HandLandmarker` at `2.5 fps` (`min_det_conf=0.22`), bridging brief occlusions (`<= 0.85 s`) surrounded by visible hands. Contiguous absences `>= 8.0 s` (or `absent_frac >= 0.55` with `max_gap >= 6.5 s`) fail (`c_3a49`, `c_5f1f`, `c_7bcd`, `c_8f82`); `4.0..8.0 s` go to review. MediaPipe is explicitly closed before loading PyTorch to avoid XNNPACK/OpenMP thread contention.

### Stage 3: Semantic Labels & Task Activity (`egoqc/label_checks.py`)
Using `ViT-B-16-SigLIP` (`webli`) at `1.0 fps` with pre-cached vocabulary embeddings:
1. **No task / sparse activity**: `0` segments with `absent_frac >= 0.80` or low motion fails as `no_task` (`c_3a49`); `0` segments with hands present or `<= 2` segments covering `< 25%` of the clip with `absent_frac >= 0.50` goes to `sparse_activity` (`review`).
2. **`labels_from_other_clip`**: Clip-level mean of per-segment maximum noun presence (`"close-up of a <noun> in hands in a kitchen"`) `< 0.048` with `>= 45%` low-noun segments (excluding heavily blurred/hands-absent clips). Isolates `c_4bf3` (`0.0383` vs `>= 0.0558` on all others).
3. **`invented_action`**: Segment in-window action similarity `< 0.015`, `>= 0.055` below clip median, and clip-max `< 0.065`. Isolates `c_47d0 s3` (`-0.036`).
4. **`wrong_timing`**: Discrete transition verbs (`take`, `open`, `remove`, `lift`, `unwrap`, `uncover`, `scoop`) after `s0` (`j > 0`) that overlap `>= 40%` with a same-noun segment and are preceded by an unlabelled `>= 1.5 s` gap; we shift the segment into the preceding gap preserving duration (`c_40c6 s1`: `2.84-4.44 s` -> `0.92-2.52 s`, truth `1.0-2.6 s`).
5. **`missing_action`**: Unlabelled gaps `>= 2.2 s` with `hand_frac >= 0.50`, active motion (`>= 4.0`), and stationary workspace (`pixel_corr(start, end) >= 0.20`, separating `c_5f1f` `0.262` from walking transition `c_5a7f` `0.118`), proposing the top SigLIP `(verb, noun)` over clip + core kitchen vocabulary (`c_5f1f`: `22.5-24.7 s`).

### Development Set Results (40 Clips, `dev_quality_key.csv`)
| Metric | Result | Notes |
|---|---|---|
| Verdict accuracy | **32 / 40 (80.0%)** | 11/11 non-label fails caught; 5/6 reviews exact (`c_383e` -> fail, cost 1) |
| Verdict cost (total) | **31** | `n_reviews = 10` (budget = 10, `over_budget_cost = 0`); 20/31 pts from 2 missed label clips |
| Label flags | **4 TP, 0 FP, 2 FN** | **F1 = 0.800**, kind accuracy = **0.667** (`4/6`) |

### Evaluation Split Summary (80 Clips, `predictions.csv` & `label_flags.csv`)
Running `.venv/Scripts/python -m egoqc --data-dir egoqc_takehome_v1 --out-dir . --split eval` end-to-end completed in `1027.7 s` (`~17.1 min`): **39 pass, 25 fail, 16 review** (safely within the 20-review budget) and **8 label flags** (`4 labels_from_other_clip`, `2 invented_action`, `2 missing_action`), including catching truncated/corrupt (`c_62c4`), dark (`c_5fb5`), frozen/dropped (`c_28ec`, `c_4b73`, `c_5013`, `c_e5d9`), and no-task (`c_05a1`) clips.

---

## 2. Alternatives Considered and Rejected

1. **Small generative VLMs (`SmolVLM2-256M-Video-Instruct`)**: Benchmarked on 10 dev segments (`~5.7 s/segment` on CPU without image splitting). Rejected due to severe prior hallucination—for example, describing `"The hands are cutting a piece of bread"` on `c_3a49` (an empty table with zero hands) and `"stirring the egg in the pan"` on `c_8dae s7` (`wash knife`).
2. **`Florence-2-base` (`<OD>` / `<MORE_DETAILED_CAPTION>`)**: Attempted for hand-cropped object grounding; rejected due to custom model code incompatibility (`forced_bos_token_id` attribute error) under `transformers 5.26.0`.
3. **Open-vocabulary object detection (`YOLOWorld`, `yolov8s-worldv2`)**: Benchmarked on 5 dev label-error clips (`~5 s/frame` CPU). Detected `washing machine` on `c_47d0`, but produced high false-positive clutter on patterned surfaces (e.g., classifying `c_40c6`'s blue tablecloth as `cloth` at `0.57` confidence) and missed the hand-occluded cloth in `c_59ca`.
4. **SigLIP zero-shot `wrong_verb` and `wrong_noun` sweeps**: Across 350 dev segments, ranking 45 verbs or 60 nouns on static hand crops suffered from strong text-prior bias (`scrub`, `dry`, `peel`, `sponge` outscoring transient verbs like `take`, `put`, `turn-on`). Even when restricted to sustained manipulation verbs across `verb_classes.csv` categories, enabling `wrong_verb` emitted **11 false positives** against 1 true positive (`c_8dae s7`), crashing dev label F1 from `0.800` to `0.364` and adding `+16` verdict cost (`pass -> fail`). Under the asymmetric rubric (`pass -> fail = 2`, precision-weighted `F1`), omitting noisy static verb/noun flags is strictly better than flooding predictions with low-precision flags.
5. **Global/relative blur without absolute sharpness floor**: Triggering `motion_blur` purely on relative `ebr` drops flagged crisp textured kitchens (`c_ce7d`, `c_ad5e`) whenever the camera briefly panned over a plain surface (`ebr` still `> 0.46`). Switching to `ebr < 0.45` cut false reviews significantly.

---

## 3. Failure Cases on Development Clips

1. **`c_59ca s2` (`wrong_noun`: labeled `wash glass`, actual `wash cloth`) — missed (`cost = 10`)**: At `2.24–4.20 s`, the hands rinse a small blue cloth under the running tap; during the middle of the action the cloth is largely occluded inside clasped palms over a metallic sink. Static `ViT-B-16-SigLIP` receives strong `"wash"` + `"sink"` context signal and gives `wash glass` (`0.083`) a normal score. Catching this reliably requires an instance-level VLM or temporal hand-object segmentation track (which is forbidden from reading `polygons/`).
2. **`c_8dae s7` (`wrong_verb`: labeled `cut knife`, actual `wash knife`) — missed (`cost = 10`)**: Holding a knife under running water vs cutting with a knife share identical object appearance (`knife` + hands). Hand-cropped SigLIP actually ranked `wash knife` (`0.103`) above `cut knife` (`0.069`), but we disabled the `wrong_verb` flagger because the same margin fired on 11 valid segments across dev. A lightweight temporal action classifier (e.g., `VideoMAE` / `X-CLIP` on GPU) would resolve verb dynamics without static bias.
3. **`c_6694`, `c_d23e`, `c_b9cd`, `c_5a7f`, `c_3cba` (`pass -> review`, `cost = 1` each)**: Fast head turns or dim lighting push `ebr < 0.45` just over `0.95 s` (e.g., `c_6694` turns between hob and sink for `1.44 s`). Lowering `blur_review_s` further to `1.25 s` fixes `c_3cba` and `c_5a7f` but misses `c_adaf` (`0.96 s`, `cost = 5`); keeping `0.95 s` reflects the rubric's 5:1 cost asymmetry against missing a `review`.

---

## 4. Scaling to 10,000 Hours of Video

10,000 hours at 25 fps is ~900M frames (~1.8M 20 s clips). Running SigLIP or MediaPipe on every clip would be wasteful; in production I would deploy the pipeline as an ordered, early-exit distributed DAG (e.g., Ray / Spark workers with NVDEC hardware decode):
1. **Header & packet triage (< 1 ms/clip, CPU)**: Inspect container moov/PTS tables via `ffprobe`/PyAV without decoding pixels to immediately drop truncated, rotated, and VFR/corrupt files.
2. **Low-res pixel & keyframe pass (~5 ms/clip, CPU)**: Decode at `4x` downsampled luma (or I-frames + sparse P-frames) to filter frozen stretches, pitch-dark clips, and extreme motion-blur clips before any neural inference.
3. **Batched GPU vision pass (~15 ms/clip on L4/T4)**: Run TensorRT hand detection + `SigLIP` / temporal `VideoMAE` embeddings in large batches (`bs=128`) on surviving clips, caching text embeddings once in shared memory.
4. **Escalation & active review queue**: Only clips with boundary scores or `labels_from_other_clip` / `invented_action` candidates go to a larger server-side VLM (e.g., `Qwen2.5-VL-7B`) or human QC queue, keeping human review strictly within the ~25% capacity budget.

---

## 5. Libraries, Models, and Tools Used

- **Python 3.11**, **`uv`**, **`pytest`**, **`pandas`**, **`numpy`**, **`scikit-learn`**, **`scipy`**, **`Pillow`**
- **`PyAV` (`av 18.1.1`)** — container/stream inspection, PTS timing, and frame decoding
- **`OpenCV` (`opencv-python-headless 5.1.0`)** — Sobel/Laplacian edge-gradient sharpness, optical flow, pixel correlation
- **`MediaPipe` (`mediapipe 1.3.0`, `hand_landmarker.task`)** — 2D hand visibility detection
- **`PyTorch` (`torch 2.15.0+cpu`)** & **`OpenCLIP` (`open-clip-torch 4.2.2`, `ViT-B-16-SigLIP` pretrained `webli`)** — zero-shot action/noun/clip alignment
- **AI coding assistant** — used for code structuring, experiment automation, and drafting/verifying tests
