"""Unit tests for vocabulary mapping, scoring logic, and synthetic video defect detectors."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pandas as pd

from egoqc.io_utils import ClipMeta, load_vocabularies, write_label_flags, write_predictions
from egoqc.label_checks import PRE_TRANSITION_VERBS, SUSTAINED_MANIP_VERBS
from egoqc.scoring import combine_verdicts, evaluate_dev_labels, evaluate_dev_verdicts
from egoqc.video_checks import run_video_checks


def _write_synthetic_mp4(path: Path, frames: list[np.ndarray], fps: int = 25, irregular_pts: bool = False) -> None:
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = frames[0].shape[1]
    stream.height = frames[0].shape[0]
    stream.pix_fmt = "yuv420p"
    if irregular_pts:
        from fractions import Fraction
        stream.time_base = Fraction(1, 1000)
    t_ms = 0
    for idx, rgb in enumerate(frames):
        vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        if irregular_pts:
            vf.pts = t_ms
            t_ms += 10 if idx % 2 == 0 else 70
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


def test_combine_verdicts_precedence() -> None:
    assert combine_verdicts("pass", "pass") == "pass"
    assert combine_verdicts("pass", "review") == "review"
    assert combine_verdicts("review", "fail") == "fail"
    assert combine_verdicts("fail", "pass") == "fail"


def test_eval_verdict_cost_and_overbudget() -> None:
    key = pd.DataFrame([
        {"clip_id": "a", "verdict": "pass", "defects": ""},
        {"clip_id": "b", "verdict": "fail", "defects": "motion_blur"},
        {"clip_id": "c", "verdict": "review", "defects": "dark"},
        {"clip_id": "d", "verdict": "pass", "defects": ""},
    ])
    preds = pd.DataFrame([
        {"clip_id": "a", "verdict": "review", "defects": ""},
        {"clip_id": "b", "verdict": "review", "defects": ""},
        {"clip_id": "c", "verdict": "pass", "defects": ""},
        {"clip_id": "d", "verdict": "fail", "defects": ""},
    ])
    res = evaluate_dev_verdicts(preds, key)
    # Costs: (pass->review)=1, (fail->review)=1, (review->pass)=5, (pass->fail)=2 => 9
    # Budget for 4 clips = ceil(0.25*4) = 1; n_reviews=2 => 1 over budget * 4 = 4 => total 13
    assert res["verdict_cost"] == 9
    assert res["over_budget_cost"] == 4
    assert res["total_cost"] == 13


def test_eval_labels_f1_and_kind() -> None:
    key = pd.DataFrame([
        {"clip_id": "c1", "label_problem": "wrong_verb", "label_segment": "s2"},
        {"clip_id": "c2", "label_problem": "missing_action", "label_segment": ""},
    ])
    flags = pd.DataFrame([
        {"clip_id": "c1", "segment_id": "s2", "problem": "wrong_verb"},
        {"clip_id": "c2", "segment_id": "", "problem": "labels_from_other_clip"},
        {"clip_id": "c3", "segment_id": "s0", "problem": "invented_action"},
    ])
    res = evaluate_dev_labels(flags, key)
    assert res["tp"] == 2
    assert res["fp"] == 1
    assert res["fn"] == 0
    assert res["kind_acc"] == 0.5


def test_vocab_mapping() -> None:
    data_dir = Path("egoqc_takehome_v1")
    if not data_dir.exists():
        return
    vocab = load_vocabularies(data_dir)
    assert vocab.map_verb("rinse") == "wash"
    assert vocab.map_verb("chopping") == "cut"
    assert vocab.map_noun("dishcloth") == "cloth"
    assert vocab.map_noun("chopping board") == "board:chopping"
    assert vocab.verb_to_category["cut"] == "split"
    assert vocab.verb_to_category["wash"] == "clean"
    assert SUSTAINED_MANIP_VERBS.isdisjoint(PRE_TRANSITION_VERBS)


def test_output_writers_match_templates(tmp_path: Path) -> None:
    tmpl = tmp_path / "pred_tmpl.csv"
    tmpl.write_text("clip_id,verdict,defects,note\nc_b,,,\nc_a,,,\n", encoding="utf-8")
    out_p = tmp_path / "predictions.csv"
    write_predictions(
        [
            {"clip_id": "c_a", "verdict": "pass", "defects": "", "note": "ok"},
            {"clip_id": "c_b", "verdict": "fail", "defects": "motion_blur", "note": "smear"},
        ],
        tmpl,
        out_p,
    )
    df_p = pd.read_csv(out_p).fillna("")
    assert df_p["clip_id"].tolist() == ["c_b", "c_a"]
    assert df_p["verdict"].tolist() == ["fail", "pass"]

    out_f = tmp_path / "label_flags.csv"
    write_label_flags([], out_f)
    df_f = pd.read_csv(out_f)
    assert list(df_f.columns) == ["clip_id", "segment_id", "problem", "verb", "noun", "start_s", "end_s", "note"]
    assert len(df_f) == 0


def test_synthetic_frozen_and_dark_detection(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    # 50 frames: 20 textured moving frames + 20 identical frozen frames + 10 moving
    base = rng.integers(40, 220, size=(240, 320, 3), dtype=np.uint8)
    frames = []
    for i in range(50):
        if i < 20:
            frames.append(np.roll(base, i * 3, axis=1))
        elif i < 40:
            frames.append(np.roll(base, 60, axis=1))
        else:
            frames.append(np.roll(base, (i - 10) * 3, axis=1))
    mp4 = tmp_path / "frozen.mp4"
    _write_synthetic_mp4(mp4, frames, fps=25)
    meta = ClipMeta("frozen", "dev", "k01", 2.0, 25.0, 50, 320, 240)
    res = run_video_checks(mp4, meta)
    assert "dropped_or_frozen_frames" in res.defects
    assert res.verdict == "fail"

    # Synthetic dark clip (4s at luma ~15)
    dark_frames = [np.full((240, 320, 3), 15, dtype=np.uint8) for _ in range(100)]
    mp4_dark = tmp_path / "dark.mp4"
    _write_synthetic_mp4(mp4_dark, dark_frames, fps=25)
    meta_dark = ClipMeta("dark", "dev", "k01", 4.0, 25.0, 100, 320, 240)
    res_dark = run_video_checks(mp4_dark, meta_dark)
    assert "dark" in res_dark.defects
    assert res_dark.verdict == "fail"


def test_synthetic_uneven_timing_detection(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    base = rng.integers(30, 220, size=(240, 320, 3), dtype=np.uint8)
    frames = [np.roll(base, i * 2, axis=1) for i in range(50)]
    mp4 = tmp_path / "jitter.mp4"
    _write_synthetic_mp4(mp4, frames, fps=25, irregular_pts=True)
    meta = ClipMeta("jitter", "dev", "k01", 2.0, 25.0, 50, 320, 240)
    res = run_video_checks(mp4, meta)
    assert "broken_file" in res.defects
    assert res.verdict == "fail"
