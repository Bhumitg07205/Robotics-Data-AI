"""End-to-end CLI entrypoint for the Egocentric Video QC checker."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from egoqc.config import QCConfig
from egoqc.io_utils import (
    ClipMeta,
    load_annotations,
    load_metadata,
    load_vocabularies,
    write_label_flags,
    write_predictions,
)
from egoqc.scoring import combine_verdicts, evaluate_dev_labels, evaluate_dev_verdicts
from egoqc.video_checks import VideoCheckResult, run_video_checks


def _video_worker(args: tuple[str, ClipMeta, QCConfig]) -> VideoCheckResult:
    data_dir_str, meta, cfg = args
    video_path = Path(data_dir_str) / "clips" / meta.split / f"{meta.clip_id}.mp4"
    return run_video_checks(video_path, meta, cfg.video)


def run_pipeline(
    data_dir: Path,
    out_dir: Path,
    split: str = "eval",
    cfg: QCConfig = QCConfig(),
    eval_dev: bool = False,
    clip_ids: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    t_start = time.time()
    metas = load_metadata(data_dir)
    annotations = load_annotations(data_dir)
    vocab = load_vocabularies(data_dir)

    target_metas = sorted(
        [
            m
            for m in metas.values()
            if m.split == split and (not clip_ids or m.clip_id in clip_ids)
        ],
        key=lambda m: m.clip_id,
    )
    print(f"[egoqc] Running QC on {len(target_metas)} '{split}' clips...", flush=True)

    # Phase 1: Technical video checks (run before loading MediaPipe or PyTorch)
    t1 = time.time()
    v_map: dict[str, VideoCheckResult] = {}
    if cfg.max_workers > 1:
        worker_args = [(str(data_dir), m, cfg) for m in target_metas]
        with ProcessPoolExecutor(max_workers=min(cfg.max_workers, 4)) as pool:
            for idx, res in enumerate(pool.map(_video_worker, worker_args)):
                v_map[res.clip_id] = res
                if (idx + 1) % 20 == 0 or (idx + 1) == len(target_metas):
                    print(f"[egoqc] Phase 1 (video checks): {idx + 1}/{len(target_metas)} ({time.time() - t1:.1f}s)", flush=True)
    else:
        for idx, m in enumerate(target_metas):
            vp = data_dir / "clips" / m.split / f"{m.clip_id}.mp4"
            v_map[m.clip_id] = run_video_checks(vp, m, cfg.video)
            if (idx + 1) % 20 == 0 or (idx + 1) == len(target_metas):
                print(f"[egoqc] Phase 1 (video checks): {idx + 1}/{len(target_metas)} ({time.time() - t1:.1f}s)", flush=True)

    # Phase 2: Hand visibility checks (run & close MediaPipe before loading PyTorch)
    from egoqc.hand_checks import HandAnalyzer

    t2 = time.time()
    hand_model_path = Path(cfg.hand_model_path)
    _ensure_hand_model(hand_model_path)
    ha = HandAnalyzer(hand_model_path, cfg.hands)
    h_map = {}
    for idx, m in enumerate(target_metas):
        vp = data_dir / "clips" / m.split / f"{m.clip_id}.mp4"
        h_map[m.clip_id] = ha.analyze_clip(vp, m)
        if (idx + 1) % 20 == 0 or (idx + 1) == len(target_metas):
            print(f"[egoqc] Phase 2 (hand checks): {idx + 1}/{len(target_metas)} ({time.time() - t2:.1f}s)", flush=True)
    ha.close()
    del ha

    # Phase 3: Semantic label & activity checks (SigLIP + temporal structure)
    from egoqc.label_checks import LabelAnalyzer

    t3 = time.time()
    la = LabelAnalyzer(
        vocab=vocab,
        model_name=cfg.siglip_model,
        pretrained=cfg.siglip_pretrained,
        cfg=cfg.labels,
    )
    la.set_verb_categories(vocab.verb_to_category)
    l_map = {}
    for idx, m in enumerate(target_metas):
        vp = data_dir / "clips" / m.split / f"{m.clip_id}.mp4"
        segs = annotations.get(m.clip_id, [])
        l_map[m.clip_id] = la.analyze_clip(vp, m, segs, v_map[m.clip_id], h_map[m.clip_id])
        if (idx + 1) % 20 == 0 or (idx + 1) == len(target_metas):
            print(f"[egoqc] Phase 3 (label checks): {idx + 1}/{len(target_metas)} ({time.time() - t3:.1f}s)", flush=True)
    la.save_cache()

    # Aggregate outputs
    pred_rows = []
    flag_rows = []
    for m in target_metas:
        vr = v_map[m.clip_id]
        hr = h_map[m.clip_id]
        lr = l_map[m.clip_id]
        verdict = combine_verdicts(vr.verdict, hr.verdict, lr.verdict)
        defects = list(dict.fromkeys(vr.defects + hr.defects + lr.defects))
        notes = vr.reasons + ([hr.reason] if hr.reason else []) + lr.notes
        pred_rows.append({
            "clip_id": m.clip_id,
            "verdict": verdict,
            "defects": ";".join(defects),
            "note": "; ".join(notes),
        })
        for fl in lr.flags:
            flag_rows.append({
                "clip_id": fl.clip_id,
                "segment_id": fl.segment_id,
                "problem": fl.problem,
                "verb": fl.verb,
                "noun": fl.noun,
                "start_s": fl.start_s,
                "end_s": fl.end_s,
                "note": fl.note,
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    preds_df = pd.DataFrame(pred_rows, columns=["clip_id", "verdict", "defects", "note"])
    flags_df = pd.DataFrame(
        flag_rows,
        columns=["clip_id", "segment_id", "problem", "verb", "noun", "start_s", "end_s", "note"],
    )

    if split == "eval" and not clip_ids:
        write_predictions(pred_rows, data_dir / "predictions_template.csv", out_dir / "predictions.csv")
        write_label_flags(flag_rows, out_dir / "label_flags.csv")
    else:
        prefix = "subset_" if clip_ids else f"{split}_"
        preds_df.to_csv(out_dir / f"{prefix}predictions.csv", index=False)
        write_label_flags(flag_rows, out_dir / f"{prefix}label_flags.csv")

    print(f"[egoqc] Done '{split}' in {time.time() - t_start:.1f}s. Verdict counts: {preds_df['verdict'].value_counts().to_dict()}", flush=True)
    print(f"[egoqc] Total label flags emitted: {len(flags_df)}", flush=True)

    if eval_dev and split == "dev":
        key_df = pd.read_csv(data_dir / "dev_quality_key.csv").fillna("")
        if clip_ids:
            key_df = key_df[key_df["clip_id"].isin(clip_ids)]
        v_eval = evaluate_dev_verdicts(preds_df, key_df)
        l_eval = evaluate_dev_labels(flags_df, key_df)
        print("\n=== DEV VERDICT EVALUATION ===", flush=True)
        print({k: v for k, v in v_eval.items() if k != "mismatches"}, flush=True)
        for mm in v_eval["mismatches"]:
            print(" ", mm, flush=True)
        print("\n=== DEV LABEL EVALUATION ===", flush=True)
        print(l_eval, flush=True)
        print(flags_df.to_string(index=False), flush=True)

    return preds_df, flags_df


def _ensure_hand_model(model_path: Path) -> None:
    if model_path.exists():
        return
    import urllib.request
    model_path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    print(f"[egoqc] Downloading MediaPipe HandLandmarker model to {model_path}...", flush=True)
    urllib.request.urlretrieve(url, model_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Egocentric Kitchen Video QC")
    parser.add_argument("--data-dir", type=Path, default=Path("egoqc_takehome_v1"))
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--split", choices=["dev", "eval"], default="eval")
    parser.add_argument("--eval-dev", action="store_true", help="Evaluate against dev_quality_key.csv when --split dev")
    parser.add_argument("--clip-ids", nargs="+", default=None, help="Optional subset of clip IDs for quick demo runs")
    args = parser.parse_args()
    run_pipeline(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        split=args.split,
        eval_dev=args.eval_dev,
        clip_ids=args.clip_ids,
    )


if __name__ == "__main__":
    main()
