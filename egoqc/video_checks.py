"""Technical video quality checks: broken files, dropped/frozen frames, darkness, and motion blur."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

from egoqc.config import VideoThresholds
from egoqc.io_utils import ClipMeta


@dataclass
class VideoCheckResult:
    clip_id: str
    fps: float
    n_decoded: int
    duration_pts: float
    defects: list[str] = field(default_factory=list)
    verdict: str = "pass"  # pass | review | fail
    reasons: list[str] = field(default_factory=list)
    # Time-series returned for downstream hand/label modules (avoiding re-decoding)
    motion_per_sec: list[float] = field(default_factory=list)
    blur_per_sec: list[float] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


def _longest_run_s(cond: np.ndarray, fps: float) -> float:
    best = cur = 0
    for flag in cond:
        if flag:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return float(best / max(fps, 1.0))


def _longest_run_frames(cond: np.ndarray) -> int:
    best = cur = 0
    for flag in cond:
        if flag:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return int(best)


def _frame_edge_sharpness(gray: np.ndarray) -> tuple[float, float]:
    """Compute fine-vs-coarse edge gradient drop (ebr) and 98th-pct Laplacian magnitude."""
    gf = gray.astype(np.float32)
    g1x = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    g1y = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    mag1 = np.sqrt(g1x * g1x + g1y * g1y)

    gb = cv2.GaussianBlur(gf, (9, 9), 2.0)
    g2x = cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3)
    g2y = cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3)
    mag2 = np.sqrt(g2x * g2x + g2y * g2y)

    # Stride 2x2 for fast percentile while preserving exact 854x480 filter scale
    m1_sub = mag1[::2, ::2]
    m2_sub = mag2[::2, ::2]
    thresh = max(float(np.percentile(m1_sub, 90)), 10.0)
    mask = m1_sub >= thresh
    if int(mask.sum()) < 25:
        ebr = 0.0
    else:
        v1 = float(m1_sub[mask].mean())
        v2 = float(m2_sub[mask].mean())
        ebr = float((v1 - v2) / max(v1, 1e-3))

    lap_abs = np.abs(cv2.Laplacian(gf, cv2.CV_32F))[::2, ::2]
    lap_p98 = float(np.percentile(lap_abs, 98))
    return ebr, lap_p98


def _has_nonzero_rotation(stream: av.video.stream.VideoStream) -> bool:
    rot_meta = stream.metadata.get("rotate", "0")
    try:
        if abs(float(rot_meta)) > 1e-3:
            return True
    except (TypeError, ValueError):
        return True
    for sd in getattr(stream.codec_context, "coded_side_data", []) or []:
        if "DISPLAYMATRIX" in str(sd):
            # Check if matrix indicates non-zero rotation if exposed
            angle = getattr(sd, "rotation", None)
            if angle is not None and abs(float(angle)) > 1e-3:
                return True
    return False


def _estimate_jump_flow(video_path: Path, jump_idx: int) -> tuple[float, float]:
    """Compute Farneback flow p90 at jump_idx -> jump_idx+1 and ratio vs local neighborhood."""
    cap = cv2.VideoCapture(str(video_path))
    start = max(0, jump_idx - 10)
    end = jump_idx + 12
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(end - start + 1):
        ok, bgr = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        frames.append(cv2.resize(gray, (427, 240), interpolation=cv2.INTER_AREA))
    cap.release()

    rel_idx = jump_idx - start
    if rel_idx < 0 or rel_idx + 1 >= len(frames):
        return 0.0, 0.0

    def flow90(a: np.ndarray, b: np.ndarray) -> float:
        fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.sqrt(fl[..., 0] ** 2 + fl[..., 1] ** 2)
        return float(np.percentile(mag, 90))

    jump_fl = flow90(frames[rel_idx], frames[rel_idx + 1])
    neigh = [
        flow90(frames[i], frames[i + 1])
        for i in range(len(frames) - 1)
        if i != rel_idx and abs(i - rel_idx) <= 8
    ]
    med_fl = float(np.median(neigh)) if neigh else 0.5
    return jump_fl, float(jump_fl / max(med_fl, 0.2))


def run_video_checks(
    video_path: Path,
    meta: ClipMeta,
    cfg: VideoThresholds = VideoThresholds(),
) -> VideoCheckResult:
    """Run technical quality checks on a single video clip."""
    res = VideoCheckResult(clip_id=meta.clip_id, fps=meta.fps, n_decoded=0, duration_pts=0.0)
    if not video_path.exists():
        res.defects.append("broken_file")
        res.verdict = "fail"
        res.reasons.append("Video file missing")
        return res

    decode_errors = 0
    pts_list: list[float] = []
    ebrs: list[float] = []
    lp98s: list[float] = []
    luma_means: list[float] = []
    luma_p90s: list[float] = []
    mads: list[float] = []
    f40s: list[float] = []
    prev_small: np.ndarray | None = None
    width = height = 0
    rotated = False

    try:
        container = av.open(str(video_path))
        if not container.streams.video:
            container.close()
            res.defects.append("broken_file")
            res.verdict = "fail"
            res.reasons.append("No video stream found")
            return res

        stream = container.streams.video[0]
        width = int(stream.codec_context.width or 0)
        height = int(stream.codec_context.height or 0)
        tb = float(stream.time_base)
        rotated = _has_nonzero_rotation(stream)

        for packet in container.demux(stream):
            try:
                for frame in packet.decode():
                    pts_s = float(frame.pts * tb) if frame.pts is not None else math.nan
                    pts_list.append(pts_s)
                    gray = frame.to_ndarray(format="gray")
                    if width == 0:
                        height, width = gray.shape[:2]
                    small = cv2.resize(gray, (214, 120), interpolation=cv2.INTER_AREA)
                    luma_means.append(float(small.mean()))
                    luma_p90s.append(float(np.percentile(small, 90)))
                    eb, l98 = (
                        _frame_edge_sharpness(gray)
                        if (len(pts_list) - 1) % 2 == 0 or not ebrs
                        else (ebrs[-1], lp98s[-1])
                    )
                    ebrs.append(eb)
                    lp98s.append(l98)

                    if prev_small is not None:
                        diff = np.abs(small.astype(np.int16) - prev_small.astype(np.int16))
                        mads.append(float(diff.mean()))
                        f40s.append(float(np.mean(diff > 40)))
                    prev_small = small
            except Exception:
                decode_errors += 1
        container.close()
    except Exception as exc:
        res.defects.append("broken_file")
        res.verdict = "fail"
        res.reasons.append(f"Container decode failure: {exc}")
        return res

    n_dec = len(pts_list)
    res.n_decoded = n_dec
    if n_dec < 10:
        res.defects.append("broken_file")
        res.verdict = "fail"
        res.reasons.append(f"Too few decoded frames ({n_dec})")
        return res

    pts_arr = np.array(pts_list, dtype=float)
    valid_pts = pts_arr[~np.isnan(pts_arr)]
    dur_pts = float(valid_pts[-1] - valid_pts[0]) if len(valid_pts) > 1 else 0.0
    res.duration_pts = dur_pts

    # 1. Broken file checks
    dts = np.diff(valid_pts)
    expected_dt = 1.0 / max(meta.fps, 1.0)
    dt_cv = float(dts.std() / dts.mean()) if len(dts) and dts.mean() > 0 else 0.0
    bad_dt_frac = float(np.mean(np.abs(dts - expected_dt) > cfg.dt_tol_frac * expected_dt)) if len(dts) else 0.0

    broken_reasons = []
    if decode_errors > 0:
        broken_reasons.append(f"decode_errors={decode_errors}")
    if rotated or (width != meta.width) or (height != meta.height):
        broken_reasons.append(f"dims={width}x{height} rot={rotated} (expected {meta.width}x{meta.height})")
    if n_dec < cfg.min_frame_ratio * meta.n_frames or dur_pts < cfg.min_duration_ratio * meta.duration_s:
        broken_reasons.append(f"truncated n_dec={n_dec}/{meta.n_frames} dur={dur_pts:.2f}/{meta.duration_s:.2f}s")
    if dt_cv > cfg.max_pts_cv or bad_dt_frac > cfg.max_bad_dt_frac:
        broken_reasons.append(f"uneven_timing dt_cv={dt_cv:.3f} bad_frac={bad_dt_frac:.3f}")

    if broken_reasons:
        res.defects.append("broken_file")
        res.verdict = "fail"
        res.reasons.append("broken_file: " + ", ".join(broken_reasons))

    # 2. Dropped or frozen frames
    mads_arr = np.array(mads, dtype=float) if mads else np.array([0.0])
    f40_arr = np.array(f40s, dtype=float) if f40s else np.array([0.0])
    max_freeze = _longest_run_frames(mads_arr < cfg.freeze_mad_thresh)

    max_imp = 0.0
    imp_idx = 0
    if len(mads_arr) >= 3:
        for i in range(1, len(mads_arr) - 1):
            neigh_max = max(mads_arr[i - 1], mads_arr[i + 1], 1.5)
            r = mads_arr[i] / neigh_max
            if r > max_imp:
                max_imp = r
                imp_idx = i

    s_f40 = pd.Series(f40_arr)
    r_f40 = s_f40.rolling(21, center=True, min_periods=5).median().to_numpy()
    f40_ratio = float(f40_arr[imp_idx] / max(r_f40[imp_idx], 0.005)) if len(f40_arr) > imp_idx else 0.0
    imp_mad = float(mads_arr[imp_idx]) if len(mads_arr) > imp_idx else 0.0

    drop_status = "pass"
    flow90 = flow_ratio = 0.0
    if max_freeze >= cfg.freeze_fail_frames:
        drop_status = "fail"
        res.reasons.append(f"frozen_frames={max_freeze}")
    elif max_freeze >= cfg.freeze_review_frames:
        drop_status = "review"
        res.reasons.append(f"frozen_frames={max_freeze}")

    if (
        max_imp >= cfg.drop_imp_thresh
        and imp_mad >= cfg.drop_mad_thresh
        and f40_ratio >= cfg.drop_f40_ratio_thresh
    ):
        flow90, flow_ratio = _estimate_jump_flow(video_path, imp_idx)
        if flow90 >= cfg.drop_flow90_fail and flow_ratio >= cfg.drop_flow_ratio_fail:
            drop_status = "fail"
            res.reasons.append(f"dropped_frames_jump@{imp_idx/meta.fps:.2f}s (flow90={flow90:.1f})")
        elif drop_status != "fail":
            drop_status = "review"
            res.reasons.append(f"small_dropped_jump@{imp_idx/meta.fps:.2f}s (flow90={flow90:.1f})")

    if drop_status != "pass":
        res.defects.append("dropped_or_frozen_frames")
        if drop_status == "fail" or res.verdict == "pass":
            res.verdict = drop_status

    # 3. Darkness
    luma_m = pd.Series(luma_means).rolling(5, center=True, min_periods=1).median().to_numpy()
    luma_90 = pd.Series(luma_p90s).rolling(5, center=True, min_periods=1).median().to_numpy()
    dark_fail_s = _longest_run_s((luma_m < cfg.dark_fail_luma_mean) & (luma_90 < cfg.dark_fail_luma_p90), meta.fps)
    dark_rev_s = _longest_run_s((luma_m < cfg.dark_review_luma_mean) & (luma_90 < cfg.dark_review_luma_p90), meta.fps)
    if dark_fail_s >= cfg.dark_fail_min_s:
        res.defects.append("dark")
        res.verdict = "fail"
        res.reasons.append(f"dark_fail={dark_fail_s:.2f}s")
    elif dark_rev_s >= cfg.dark_review_min_s:
        res.defects.append("dark")
        if res.verdict == "pass":
            res.verdict = "review"
        res.reasons.append(f"dark_review={dark_rev_s:.2f}s")

    # 4. Motion blur
    ebr_s = pd.Series(ebrs).rolling(5, center=True, min_periods=1).median().to_numpy()
    lp98_s = pd.Series(lp98s).rolling(5, center=True, min_periods=1).median().to_numpy()
    ebr_norm = ebr_s / max(float(np.percentile(ebr_s, 90)), 0.1)
    l98_norm = lp98_s / max(float(np.percentile(lp98_s, 90)), 10.0)

    blur_abs_s = _longest_run_s(ebr_s < cfg.blur_abs_ebr, meta.fps)
    blur_rel_s = _longest_run_s(
        (ebr_s < 0.50) & (ebr_norm < cfg.blur_rel_ebr_norm) & (l98_norm < cfg.blur_rel_l98_norm),
        meta.fps,
    )
    frac_low = float(np.mean((ebr_s < cfg.blur_abs_ebr) | (lp98_s < 28.0)))
    ebr_p50 = float(np.median(ebr_s))

    blur_status = "pass"
    if blur_abs_s >= cfg.blur_fail_s or (frac_low >= cfg.blur_frac_low_fail and ebr_p50 < cfg.blur_ebr_p50_fail):
        blur_status = "fail"
        res.reasons.append(f"motion_blur_fail={blur_abs_s:.2f}s (frac={frac_low:.2f})")
    elif blur_abs_s >= cfg.blur_review_s or blur_rel_s >= cfg.blur_rel_review_s:
        blur_status = "review"
        res.reasons.append(f"motion_blur_review(abs={blur_abs_s:.2f}s,rel={blur_rel_s:.2f}s)")

    if blur_status != "pass":
        res.defects.append("motion_blur")
        if blur_status == "fail" or res.verdict == "pass":
            res.verdict = blur_status

    # 1-second summaries for downstream activity checks
    fps_int = max(1, int(round(meta.fps)))
    n_sec = max(1, int(math.ceil(n_dec / fps_int)))
    motion_sec = []
    blur_sec = []
    for s in range(n_sec):
        a, b = s * fps_int, min(n_dec - 1, (s + 1) * fps_int)
        if b > a and a < len(mads_arr):
            motion_sec.append(float(np.mean(mads_arr[a:min(b, len(mads_arr))])))
        else:
            motion_sec.append(0.0)
        blur_sec.append(float(np.mean(ebr_s[a:min(b + 1, len(ebr_s))])))

    res.motion_per_sec = motion_sec
    res.blur_per_sec = blur_sec
    res.metrics = {
        "dt_cv": round(dt_cv, 4),
        "max_freeze": float(max_freeze),
        "max_imp": round(max_imp, 2),
        "flow90": round(flow90, 2),
        "dark_fail_s": round(dark_fail_s, 2),
        "dark_rev_s": round(dark_rev_s, 2),
        "blur_abs_s": round(blur_abs_s, 2),
        "blur_rel_s": round(blur_rel_s, 2),
        "frac_blur": round(frac_low, 3),
        "ebr_p50": round(ebr_p50, 3),
    }
    return res
