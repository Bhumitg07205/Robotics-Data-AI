"""Central thresholds and model configuration for the Egocentric Video QC pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VideoThresholds:
    # Broken file checks
    min_frame_ratio: float = 0.90
    min_duration_ratio: float = 0.90
    max_pts_cv: float = 0.08
    max_bad_dt_frac: float = 0.05
    dt_tol_frac: float = 0.15

    # Frozen / dropped frame checks
    freeze_mad_thresh: float = 0.08
    freeze_fail_frames: int = 15
    freeze_review_frames: int = 7

    drop_imp_thresh: float = 4.4
    drop_mad_thresh: float = 18.0
    drop_f40_ratio_thresh: float = 18.0
    drop_flow90_fail: float = 7.2
    drop_flow_ratio_fail: float = 9.5

    # Darkness checks
    dark_review_luma_mean: float = 50.0
    dark_review_luma_p90: float = 90.0
    dark_review_min_s: float = 1.5
    dark_fail_luma_mean: float = 42.0
    dark_fail_luma_p90: float = 75.0
    dark_fail_min_s: float = 3.5

    # Motion blur checks (edge-gradient sharpness drop)
    blur_abs_ebr: float = 0.45
    blur_fail_s: float = 2.5
    blur_review_s: float = 0.95
    blur_rel_ebr_norm: float = 0.72
    blur_rel_l98_norm: float = 0.48
    blur_rel_review_s: float = 99.0
    blur_frac_low_fail: float = 0.85
    blur_ebr_p50_fail: float = 0.42


@dataclass(frozen=True)
class HandThresholds:
    sample_fps: float = 2.5
    min_det_conf: float = 0.22
    min_pres_conf: float = 0.22
    gap_fill_s: float = 0.85
    fail_stretch_s: float = 8.0
    review_stretch_s: float = 4.0
    fail_absent_frac: float = 0.50


@dataclass(frozen=True)
class LabelThresholds:
    clip_other_mean_sim: float = 0.062
    clip_other_low_frac: float = 0.45
    seg_suspicious_sim: float = 0.055
    seg_rel_drop: float = 0.028
    timing_shift_min_s: float = 1.25
    timing_gain_min: float = 0.018
    missing_min_gap_s: float = 2.2
    missing_min_hand_frac: float = 0.50
    missing_min_motion: float = 4.0
    enable_verb_swap_flag: bool = False


@dataclass(frozen=True)
class QCConfig:
    video: VideoThresholds = VideoThresholds()
    hands: HandThresholds = HandThresholds()
    labels: LabelThresholds = LabelThresholds()
    siglip_model: str = "ViT-B-16-SigLIP"
    siglip_pretrained: str = "webli"
    vlm_model: str = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
    hand_model_path: str = "models/hand_landmarker.task"
    max_workers: int = 1
