"""Hand visibility checks using MediaPipe HandLandmarker with temporal gap smoothing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from egoqc.config import HandThresholds
from egoqc.io_utils import ClipMeta


@dataclass
class HandCheckResult:
    clip_id: str
    sample_times: list[float] = field(default_factory=list)
    hand_visible: list[bool] = field(default_factory=list)
    hand_boxes: list[tuple[int, int, int, int] | None] = field(default_factory=list)
    max_no_hand_stretch_s: float = 0.0
    absent_frac: float = 0.0
    verdict: str = "pass"
    defects: list[str] = field(default_factory=list)
    reason: str = ""


class HandAnalyzer:
    """Reusable MediaPipe HandLandmarker wrapper for egocentric hand detection."""

    def __init__(self, model_path: Path, cfg: HandThresholds = HandThresholds()) -> None:
        self.cfg = cfg
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=cfg.min_det_conf,
            min_hand_presence_confidence=cfg.min_pres_conf,
        )
        self._detector = mp_vision.HandLandmarker.create_from_options(options)

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> "HandAnalyzer":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def detect_all_hands(self, rgb: np.ndarray) -> list[tuple[str, float, list[tuple[float, float]], tuple[int, int, int, int]]]:
        """Detect all hands in RGB frame, returning [(handedness, score, pts_xy, bbox_xyxy)]."""
        h, w = rgb.shape[:2]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._detector.detect(mp_img)
        if not res.hand_landmarks:
            return []
        out = []
        for idx, hl in enumerate(res.hand_landmarks):
            pts = [(lm.x * w, lm.y * h) for lm in hl]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            box = (max(0, int(min(xs))), max(0, int(min(ys))), min(w, int(max(xs))), min(h, int(max(ys))))
            if res.handedness and idx < len(res.handedness):
                label = res.handedness[idx][0].category_name
                score = float(res.handedness[idx][0].score)
            else:
                label, score = "Unknown", 0.0
            out.append((label, score, pts, box))
        return out

    def detect_frame(self, rgb: np.ndarray) -> tuple[bool, tuple[int, int, int, int] | None]:
        """Detect hands in an RGB uint8 frame and return (visible, bbox_xyxy)."""
        hands = self.detect_all_hands(rgb)
        if not hands:
            return False, None
        x1 = min(b[0] for _, _, _, b in hands)
        y1 = min(b[1] for _, _, _, b in hands)
        x2 = max(b[2] for _, _, _, b in hands)
        y2 = max(b[3] for _, _, _, b in hands)
        return True, (x1, y1, x2, y2)

    def analyze_clip(self, video_path: Path, meta: ClipMeta) -> HandCheckResult:
        res = HandCheckResult(clip_id=meta.clip_id)
        if not video_path.exists():
            return res

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or meta.fps or 25.0
        step = max(1, int(round(fps / self.cfg.sample_fps)))
        dt = step / fps

        times: list[float] = []
        vis: list[bool] = []
        boxes: list[tuple[int, int, int, int] | None] = []
        f_idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if f_idx % step == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                seen, box = self.detect_frame(rgb)
                times.append(f_idx / fps)
                vis.append(seen)
                boxes.append(box)
            f_idx += 1
        cap.release()

        if not vis:
            return res

        # Bridge brief detection dropouts (<= gap_fill_s) surrounded by visible hands
        filled = np.array(vis, dtype=bool)
        max_fill_steps = max(1, int(round(self.cfg.gap_fill_s / dt)))
        n = len(filled)
        i = 0
        while i < n:
            if not filled[i]:
                j = i
                while j < n and not filled[j]:
                    j += 1
                if i > 0 and j < n and (j - i) <= max_fill_steps:
                    filled[i:j] = True
                i = j
            else:
                i += 1

        # Longest contiguous absence
        best = cur = 0
        for flag in ~filled:
            if flag:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        max_gap_s = float(best * dt)
        absent_frac = float(np.mean(~filled))

        res.sample_times = times
        res.hand_visible = filled.tolist()
        res.hand_boxes = boxes
        res.max_no_hand_stretch_s = round(max_gap_s, 2)
        res.absent_frac = round(absent_frac, 3)

        if max_gap_s >= self.cfg.fail_stretch_s or (absent_frac >= 0.55 and max_gap_s >= 6.5):
            res.verdict = "fail"
            res.defects.append("hands_not_visible")
            res.reason = f"hands absent max_gap={max_gap_s:.1f}s absent_frac={absent_frac:.2f}"
        elif max_gap_s >= self.cfg.review_stretch_s:
            res.verdict = "review"
            res.defects.append("hands_not_visible")
            res.reason = f"hands absent stretch={max_gap_s:.1f}s"

        return res
