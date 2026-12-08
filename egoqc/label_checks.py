"""Semantic label verification, timing alignment, no-task/sparse-activity, and missing-action checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image

from egoqc.config import LabelThresholds
from egoqc.hand_checks import HandCheckResult
from egoqc.io_utils import ActionSegment, ClipMeta, VocabIndex
from egoqc.video_checks import VideoCheckResult


# Sustained manipulation verbs where static/multi-frame appearance meaningfully distinguishes category
SUSTAINED_MANIP_VERBS = {
    "cut", "wash", "mix", "pour", "peel", "dry", "scrub", "cook",
    "grate", "fold", "apply", "squeeze", "shake", "crush", "knead", "brush",
}

# Discrete transition verbs sensitive to overlap-induced timing shifts
PRE_TRANSITION_VERBS = {"take", "open", "remove", "lift", "unwrap", "uncover", "scoop"}
POST_TRANSITION_VERBS = {"put", "close", "insert", "throw", "drop"}

CORE_VERBS = [
    "take", "put", "wash", "open", "close", "insert", "turn-on", "cut", "turn-off",
    "pour", "mix", "move", "remove", "dry", "scrub", "check", "fill", "peel",
    "shake", "scoop", "fold", "look",
]

CORE_NOUNS = [
    "tap", "spoon", "plate", "cupboard", "knife", "pan", "lid", "bowl", "drawer",
    "sponge", "glass", "fridge", "cup", "fork", "bottle", "onion", "cloth",
    "board:chopping", "bag", "spatula", "container", "box", "hob", "package", "pot",
    "bread", "cheese", "jar", "sink", "towel", "milk", "food",
]


@dataclass
class LabelFlag:
    clip_id: str
    segment_id: str
    problem: str
    verb: str = ""
    noun: str = ""
    start_s: str | float = ""
    end_s: str | float = ""
    note: str = ""


@dataclass
class LabelCheckResult:
    clip_id: str
    verdict: str = "pass"
    defects: list[str] = field(default_factory=list)
    flags: list[LabelFlag] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _phrase(verb: str, noun: str) -> str:
    return f"first-person kitchen video of hands {verb.replace('-', ' ')}ing {noun.replace(':', ' ')}"


def _sample_clip_for_labels(
    video_path: Path,
    meta: ClipMeta,
    segs: list[ActionSegment],
    hand_res: HandCheckResult,
    collect_seg_crops: bool = False,
) -> tuple[np.ndarray, list[Image.Image], list[np.ndarray], dict[int, list[Image.Image]]]:
    """Decode video once sequentially, returning 1fps full frames, gray small frames, and segment hand-crops."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or meta.fps or 25.0
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or meta.n_frames
    step = max(1, int(round(fps / 1.0)))

    # Precompute target frame indices for sustained-verb segment crops
    target_frames: dict[int, list[int]] = {}
    if collect_seg_crops:
        for j, s in enumerate(segs):
            if s.verb in SUSTAINED_MANIP_VERBS:
                for alpha in (0.18, 0.40, 0.62, 0.85):
                    fn = min(max(0, total_f - 1), max(0, int(round((s.start_s + alpha * (s.end_s - s.start_s)) * fps))))
                    target_frames.setdefault(fn, []).append(j)

    times: list[float] = []
    full_imgs: list[Image.Image] = []
    small_grays: list[np.ndarray] = []
    seg_crops: dict[int, list[Image.Image]] = {j: [] for j in range(len(segs))}

    hand_times = np.array(hand_res.sample_times) if hand_res.sample_times else np.array([])

    def _crop_using_cached_box(rgb: np.ndarray, t_s: float) -> Image.Image:
        h, w = rgb.shape[:2]
        if len(hand_times) > 0:
            hi = int(np.argmin(np.abs(hand_times - t_s)))
            box = hand_res.hand_boxes[hi] if hi < len(hand_res.hand_boxes) else None
            if box is not None and abs(float(hand_times[hi]) - t_s) <= 0.6:
                x1, y1, x2, y2 = max(0, box[0] - 75), max(0, box[1] - 75), min(w, box[2] + 75), min(h, box[3] + 75)
                if x2 - x1 >= 32 and y2 - y1 >= 32:
                    return Image.fromarray(cv2.resize(rgb[y1:y2, x1:x2], (256, 256)))
        return Image.fromarray(cv2.resize(rgb[h // 4 :, w // 6 : 5 * w // 6], (256, 256)))

    f_idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        need_full = f_idx % step == 0
        need_seg = f_idx in target_frames
        if need_full or need_seg:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t_s = f_idx / fps
            if need_full:
                times.append(t_s)
                full_imgs.append(Image.fromarray(cv2.resize(rgb, (256, 256))))
                small_grays.append(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (160, 90)))
            if need_seg:
                crop = _crop_using_cached_box(rgb, t_s)
                for j in target_frames[f_idx]:
                    seg_crops[j].append(crop)
        f_idx += 1
    cap.release()
    return np.array(times, dtype=float), full_imgs, small_grays, seg_crops


class LabelAnalyzer:
    """Zero-shot SigLIP + temporal-structural label verifier and corrector."""

    def __init__(
        self,
        vocab: VocabIndex,
        model_name: str = "ViT-B-16-SigLIP",
        pretrained: str = "webli",
        cache_path: Path = Path("models/siglip_vocab_cache.pt"),
        cfg: LabelThresholds = LabelThresholds(),
    ) -> None:
        self.vocab = vocab
        self.cfg = cfg
        self.verb_to_cat: dict[str, str] = {}
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        self._txt_cache: dict[str, torch.Tensor] = {}
        self._load_or_build_cache(cache_path)

    def set_verb_categories(self, verb_to_cat: dict[str, str]) -> None:
        self.verb_to_cat = verb_to_cat

    def _encode_txt(self, texts: list[str]) -> torch.Tensor:
        missing = list(dict.fromkeys(t for t in texts if t not in self._txt_cache))
        if missing:
            with torch.no_grad():
                for i in range(0, len(missing), 128):
                    chunk = missing[i : i + 128]
                    feats = self.model.encode_text(self.tokenizer(chunk))
                    feats = feats / feats.norm(dim=-1, keepdim=True)
                    for t, vec in zip(chunk, feats):
                        self._txt_cache[t] = vec.cpu()
        return torch.stack([self._txt_cache[t] for t in texts], dim=0)

    def _encode_imgs(self, imgs: list[Image.Image], bs: int = 12) -> torch.Tensor:
        if not imgs:
            return torch.empty((0, 768))
        out = []
        with torch.no_grad():
            for i in range(0, len(imgs), bs):
                batch = torch.stack([self.preprocess(im) for im in imgs[i : i + bs]])
                feats = self.model.encode_image(batch)
                out.append(feats / feats.norm(dim=-1, keepdim=True))
        return torch.cat(out, dim=0)

    def _load_or_build_cache(self, cache_path: Path) -> None:
        if cache_path.exists():
            try:
                loaded = torch.load(cache_path, map_location="cpu", weights_only=True)
                if isinstance(loaded, dict):
                    self._txt_cache.update(loaded)
                    return
            except Exception:
                pass
        # Pre-encode all 300 noun-presence prompts + core verb-only prompts once
        prompts = [f"close-up of a {n.replace(':', ' ')} in hands in a kitchen" for n in self.vocab.nouns]
        prompts += [f"first-person kitchen video of hands {v.replace('-', ' ')}ing something" for v in CORE_VERBS]
        self._encode_txt(prompts)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._txt_cache, cache_path)

    def save_cache(self, cache_path: Path = Path("models/siglip_vocab_cache.pt")) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._txt_cache, cache_path)

    def analyze_clip(
        self,
        video_path: Path,
        meta: ClipMeta,
        segs: list[ActionSegment],
        video_res: VideoCheckResult,
        hand_res: HandCheckResult,
    ) -> LabelCheckResult:
        res = LabelCheckResult(clip_id=meta.clip_id)

        # 0. No-task and sparse-activity checks
        total_label_dur = sum(max(0.0, s.end_s - s.start_s) for s in segs)
        cov_frac = total_label_dur / max(meta.duration_s, 1.0)
        mean_mot = float(np.mean(video_res.motion_per_sec)) if video_res.motion_per_sec else 0.0

        if not segs:
            if hand_res.absent_frac >= 0.80 or mean_mot < 4.0:
                res.defects.append("no_task")
                res.verdict = "fail"
                res.notes.append("0 action segments and no active task")
            else:
                res.defects.append("sparse_activity")
                res.verdict = "review"
                res.notes.append("0 action segments but hands/motion present")
            return res

        if len(segs) <= 2 and cov_frac < 0.25 and hand_res.absent_frac >= 0.50:
            res.defects.append("sparse_activity")
            res.verdict = "review"
            res.notes.append(f"sparse labels ({cov_frac:.2f} coverage, {len(segs)} segs)")

        if "broken_file" in video_res.defects and video_res.n_decoded < 10:
            return res

        times, full_imgs, small_grays, seg_crops = _sample_clip_for_labels(
            video_path, meta, segs, hand_res, collect_seg_crops=self.cfg.enable_verb_swap_flag
        )
        if len(full_imgs) == 0:
            return res

        full_feats = self._encode_imgs(full_imgs, bs=12)
        seg_tx = self._encode_txt([_phrase(s.verb, s.noun) for s in segs])
        noun_tx = self._encode_txt([f"close-up of a {n.replace(':', ' ')} in hands in a kitchen" for n in segs_nouns(segs)])
        sim_seg = (full_feats @ seg_tx.T).numpy()  # (T, S)
        sim_noun = (full_feats @ noun_tx.T).numpy()  # (T, S)

        # Per-segment in-window and clip-max similarity
        in_sims = []
        best_sims = []
        noun_maxes = []
        for j, s in enumerate(segs):
            mask = (times >= s.start_s - 0.35) & (times <= s.end_s + 0.35)
            if not mask.any():
                k = int(np.argmin(np.abs(times - 0.5 * (s.start_s + s.end_s))))
                in_sims.append(float(sim_seg[k, j]))
            else:
                in_sims.append(float(sim_seg[mask, j].mean()))
            best_sims.append(float(sim_seg[:, j].max()))
            noun_maxes.append(float(sim_noun[:, j].max()))

        mean_noun_max = float(np.mean(noun_maxes))
        frac_low_noun = float(np.mean(np.array(noun_maxes) < 0.060))
        clip_med_sim = float(np.median(in_sims))
        heavy_blur = video_res.metrics.get("frac_blur", 0.0) >= 0.80

        # 1. labels_from_other_clip
        if (
            not heavy_blur
            and hand_res.absent_frac < 0.65
            and mean_noun_max < 0.048
            and frac_low_noun >= 0.45
        ):
            res.defects.append("wrong_labels")
            res.verdict = "fail"
            res.flags.append(LabelFlag(
                clip_id=meta.clip_id,
                segment_id="",
                problem="labels_from_other_clip",
                note=f"mean_noun_max={mean_noun_max:.4f} frac_low={frac_low_noun:.2f}",
            ))
            return res

        # 2. invented_action
        invented_idxs: set[int] = set()
        for j, s in enumerate(segs):
            if (
                in_sims[j] < 0.015
                and (clip_med_sim - in_sims[j]) >= 0.055
                and best_sims[j] < 0.065
            ):
                invented_idxs.add(j)
                res.flags.append(LabelFlag(
                    clip_id=meta.clip_id,
                    segment_id=s.segment_id,
                    problem="invented_action",
                    verb=s.verb,
                    noun=s.noun,
                    start_s=round(s.start_s, 2),
                    end_s=round(s.end_s, 2),
                    note=f"in_sim={in_sims[j]:.3f} best_sim={best_sims[j]:.3f}",
                ))

        # 3. wrong_verb (opt-in; disabled by default due to static CLIP false-positive rate)
        if self.cfg.enable_verb_swap_flag:
            for j, s in enumerate(segs):
                if j in invented_idxs or s.verb not in SUSTAINED_MANIP_VERBS:
                    continue
                crops = seg_crops.get(j, [])
                if len(crops) < 2:
                    continue
                cf = self._encode_imgs(crops, bs=8).mean(dim=0, keepdim=True)
                cf = cf / cf.norm(dim=-1, keepdim=True)
                vcands = list(dict.fromkeys([s.verb] + CORE_VERBS))
                vtx = self._encode_txt([_phrase(v, s.noun) for v in vcands])
                sc = (cf @ vtx.T).squeeze(0).numpy()
                bi = int(np.argmax(sc))
                best_v = vcands[bi]
                margin = float(sc[bi] - sc[0])
                rank = int((sc > sc[0]).sum() + 1)
                cat_given = self.verb_to_cat.get(s.verb, s.verb)
                cat_best = self.verb_to_cat.get(best_v, best_v)
                if best_v != s.verb and cat_best != cat_given and margin >= 0.022 and rank >= 10:
                    res.flags.append(LabelFlag(
                        clip_id=meta.clip_id,
                        segment_id=s.segment_id,
                        problem="wrong_verb",
                        verb=best_v,
                        noun=s.noun,
                        start_s=round(s.start_s, 2),
                        end_s=round(s.end_s, 2),
                        note=f"{s.verb}->{best_v} margin={margin:.3f} rank={rank}",
                    ))

        # 4. wrong_timing (discrete transition overlapping same-noun action + adjacent active unlabelled gap)
        for j, s in enumerate(segs):
            if j in invented_idxs or j == 0:
                continue
            dur = max(0.2, s.end_s - s.start_s)
            same_noun_overlaps = [
                k for k, other in enumerate(segs)
                if k != j
                and other.noun == s.noun
                and max(0.0, min(s.end_s, other.end_s) - max(s.start_s, other.start_s)) / dur >= 0.40
            ]
            if not same_noun_overlaps:
                continue
            if s.verb in PRE_TRANSITION_VERBS:
                prev_end = max([segs[k].end_s for k in range(j)] or [0.0])
                gap = s.start_s - prev_end
                if gap >= 1.5:
                    # Place inside active hand region of [prev_end, s.start_s]
                    new_end = min(s.start_s - 0.1, prev_end + min(gap, dur + 0.6))
                    new_start = max(prev_end, new_end - dur)
                    if abs(new_start - s.start_s) >= self.cfg.timing_shift_min_s:
                        res.flags.append(LabelFlag(
                            clip_id=meta.clip_id,
                            segment_id=s.segment_id,
                            problem="wrong_timing",
                            verb=s.verb,
                            noun=s.noun,
                            start_s=round(new_start, 2),
                            end_s=round(new_end, 2),
                            note=f"pre_gap={gap:.2f}s overlaps same-noun seg",
                        ))

        # 5. missing_action (unlabelled stationary gap with hands + motion)
        covered = np.zeros(len(times), dtype=bool)
        for s in segs:
            covered |= (times >= s.start_s - 0.25) & (times <= s.end_s + 0.25)

        hand_times = np.array(hand_res.sample_times) if hand_res.sample_times else np.array([])
        hand_vis = np.array(hand_res.hand_visible) if hand_res.hand_visible else np.array([], dtype=bool)

        gaps: list[tuple[int, int]] = []
        cur_start = None
        for k, cov in enumerate(covered):
            if not cov and cur_start is None:
                cur_start = k
            elif cov and cur_start is not None:
                if times[k - 1] - times[cur_start] >= self.cfg.missing_min_gap_s:
                    gaps.append((cur_start, k - 1))
                cur_start = None
        if cur_start is not None and times[-1] - times[cur_start] >= self.cfg.missing_min_gap_s:
            gaps.append((cur_start, len(times) - 1))

        for i1, i2 in gaps:
            t1, t2 = float(times[i1]), float(times[i2])
            if len(hand_times) > 0:
                hm = (hand_times >= t1) & (hand_times <= t2)
                h_frac = float(hand_vis[hm].mean()) if hm.any() else 0.0
            else:
                h_frac = 0.0
            if h_frac < self.cfg.missing_min_hand_frac:
                continue
            # Check motion and stationary workspace (pixel correlation between ends >= 0.20)
            g1, g2 = small_grays[i1], small_grays[i2]
            pix_corr = float(np.corrcoef(g1.ravel(), g2.ravel())[0, 1]) if g1.std() > 1 and g2.std() > 1 else 0.0
            mot_vals = video_res.motion_per_sec[int(t1) : min(len(video_res.motion_per_sec), int(t2) + 1)]
            mot_mean = float(np.mean(mot_vals)) if mot_vals else 0.0
            if pix_corr < 0.20 or mot_mean < self.cfg.missing_min_motion:
                continue

            # Propose (verb, noun) using gap frames against clip nouns + common nouns
            gap_feat = full_feats[i1 : i2 + 1].mean(dim=0, keepdim=True)
            gap_feat = gap_feat / gap_feat.norm(dim=-1, keepdim=True)
            cand_nouns = list(dict.fromkeys([s.noun for s in segs] + CORE_NOUNS[:15]))
            ntx = self._encode_txt([f"close-up of a {n.replace(':', ' ')} in hands in a kitchen" for n in cand_nouns])
            best_noun = cand_nouns[int(np.argmax((gap_feat @ ntx.T).squeeze(0).numpy()))]
            vtx = self._encode_txt([_phrase(v, best_noun) for v in CORE_VERBS])
            best_verb = CORE_VERBS[int(np.argmax((gap_feat @ vtx.T).squeeze(0).numpy()))]
            res.flags.append(LabelFlag(
                clip_id=meta.clip_id,
                segment_id="",
                problem="missing_action",
                verb=best_verb,
                noun=best_noun,
                start_s=round(t1 + 0.5, 2),
                end_s=round(t2 - 0.3, 2),
                note=f"unlabelled active gap hand={h_frac:.2f} corr={pix_corr:.2f}",
            ))

        if res.flags:
            res.defects.append("wrong_labels")
            res.verdict = "fail"
            res.notes.append("; ".join(f"{fl.problem}({fl.segment_id or 'clip'})" for fl in res.flags))

        return res


def segs_nouns(segs: list[ActionSegment]) -> list[str]:
    return [s.noun for s in segs]
