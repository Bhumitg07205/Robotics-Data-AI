"""I/O utilities for loading dataset metadata, annotations, vocabularies, and writing QC outputs."""

from __future__ import annotations

import ast
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class ClipMeta:
    clip_id: str
    split: str
    kitchen: str
    duration_s: float
    fps: float
    n_frames: int
    width: int
    height: int


@dataclass(frozen=True)
class ActionSegment:
    segment_id: str
    start_s: float
    end_s: float
    start_frame: int
    end_frame: int
    verb: str
    noun: str
    verb_class: int
    noun_class: int
    truncated: bool


@dataclass
class VocabIndex:
    verbs: list[str]
    nouns: list[str]
    verb_to_id: dict[str, int]
    noun_to_id: dict[str, int]
    word_to_verb: dict[str, str]
    word_to_noun: dict[str, str]
    verb_to_category: dict[str, str] = None  # type: ignore[assignment]

    def map_verb(self, raw: str) -> str | None:
        key = raw.strip().lower().replace("_", "-").replace(" ", "-")
        if key in self.verb_to_id:
            return key
        if key in self.word_to_verb:
            return self.word_to_verb[key]
        # Simple morphological fallback (e.g. washing -> wash, chopping -> chop, cuts -> cut)
        for cand in _stem_candidates(key):
            if cand in self.verb_to_id:
                return cand
            if cand in self.word_to_verb:
                return self.word_to_verb[cand]
        return None

    def map_noun(self, raw: str) -> str | None:
        key = raw.strip().lower().replace("_", ":").replace(" ", ":")
        plain = raw.strip().lower().replace("_", " ")
        for probe in (key, plain, plain.replace(" ", ":")):
            if probe in self.noun_to_id:
                return probe
            if probe in self.word_to_noun:
                return self.word_to_noun[probe]
        # Singularization & reverse compound order ("chopping board" -> "board:chopping")
        parts = plain.split()
        if len(parts) == 2:
            rev = f"{parts[1]}:{parts[0]}"
            if rev in self.noun_to_id:
                return rev
            if rev in self.word_to_noun:
                return self.word_to_noun[rev]
        for cand in _noun_stem_candidates(plain):
            if cand in self.noun_to_id:
                return cand
            if cand in self.word_to_noun:
                return self.word_to_noun[cand]
        return None


def _stem_candidates(w: str) -> list[str]:
    cands = [w]
    if w.endswith("ing") and len(w) > 4:
        base = w[:-3]
        cands.extend([base, base + "e"])
        if len(base) >= 2 and base[-1] == base[-2]:
            cands.append(base[:-1])
    if w.endswith("es") and len(w) > 3:
        cands.append(w[:-2])
    if w.endswith("s") and len(w) > 2:
        cands.append(w[:-1])
    if w.endswith("ed") and len(w) > 3:
        cands.extend([w[:-2], w[:-1]])
    return cands


def _noun_stem_candidates(w: str) -> list[str]:
    cands = [w]
    if w.endswith("ies") and len(w) > 4:
        cands.append(w[:-3] + "y")
    if w.endswith("es") and len(w) > 3:
        cands.append(w[:-2])
    if w.endswith("s") and len(w) > 2 and not w.endswith("ss"):
        cands.append(w[:-1])
    return cands


def load_metadata(data_dir: Path) -> dict[str, ClipMeta]:
    df = pd.read_csv(data_dir / "metadata.csv")
    out: dict[str, ClipMeta] = {}
    for row in df.to_dict("records"):
        cid = str(row["clip_id"])
        out[cid] = ClipMeta(
            clip_id=cid,
            split=str(row["split"]),
            kitchen=str(row["kitchen"]),
            duration_s=float(row["duration_s"]),
            fps=float(row["fps"]),
            n_frames=int(row["n_frames"]),
            width=int(row["width"]),
            height=int(row["height"]),
        )
    return out


def load_annotations(data_dir: Path) -> dict[str, list[ActionSegment]]:
    with open(data_dir / "annotations.json", encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, list[ActionSegment]] = {}
    for clip in raw["clips"]:
        cid = str(clip["clip_id"])
        segs = [
            ActionSegment(
                segment_id=str(s["segment_id"]),
                start_s=float(s["start_s"]),
                end_s=float(s["end_s"]),
                start_frame=int(s["start_frame"]),
                end_frame=int(s["end_frame"]),
                verb=str(s["verb"]),
                noun=str(s["noun"]),
                verb_class=int(s["verb_class"]),
                noun_class=int(s["noun_class"]),
                truncated=bool(s["truncated"]),
            )
            for s in clip.get("segments", [])
        ]
        out[cid] = segs
    return out


def load_vocabularies(data_dir: Path) -> VocabIndex:
    vdf = pd.read_csv(data_dir / "label_vocabulary" / "verb_classes.csv")
    ndf = pd.read_csv(data_dir / "label_vocabulary" / "noun_classes.csv")

    verbs = vdf["verb"].astype(str).tolist()
    nouns = ndf["noun"].astype(str).tolist()
    verb_to_id = {v: int(i) for i, v in zip(vdf["id"], verbs)}
    noun_to_id = {n: int(i) for i, n in zip(ndf["id"], nouns)}

    word_to_verb: dict[str, str] = {}
    for verb, covered in zip(verbs, vdf["words_covered"]):
        word_to_verb[verb] = verb
        try:
            words = ast.literal_eval(str(covered))
        except Exception:
            words = []
        for w in words:
            w_clean = str(w).strip().lower()
            word_to_verb.setdefault(w_clean, verb)

    word_to_noun: dict[str, str] = {}
    for noun, covered in zip(nouns, ndf["words_covered"]):
        word_to_noun[noun] = noun
        word_to_noun.setdefault(noun.replace(":", " "), noun)
        try:
            words = ast.literal_eval(str(covered))
        except Exception:
            words = []
        for w in words:
            w_clean = str(w).strip().lower()
            word_to_noun.setdefault(w_clean, noun)
            word_to_noun.setdefault(w_clean.replace(":", " "), noun)

    verb_to_category = {str(v): str(c) for v, c in zip(vdf["verb"], vdf["category"])}

    return VocabIndex(
        verbs=verbs,
        nouns=nouns,
        verb_to_id=verb_to_id,
        noun_to_id=noun_to_id,
        word_to_verb=word_to_verb,
        word_to_noun=word_to_noun,
        verb_to_category=verb_to_category,
    )


def write_predictions(rows: list[dict[str, Any]], template_path: Path, out_path: Path) -> None:
    tmpl = pd.read_csv(template_path)
    by_id = {r["clip_id"]: r for r in rows}
    ordered = []
    for cid in tmpl["clip_id"]:
        r = by_id[cid]
        ordered.append({
            "clip_id": cid,
            "verdict": r["verdict"],
            "defects": r.get("defects", ""),
            "note": r.get("note", ""),
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ordered, columns=["clip_id", "verdict", "defects", "note"]).to_csv(
        out_path, index=False, quoting=csv.QUOTE_MINIMAL
    )


def write_label_flags(rows: list[dict[str, Any]], out_path: Path) -> None:
    cols = ["clip_id", "segment_id", "problem", "verb", "noun", "start_s", "end_s", "note"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    df.to_csv(out_path, index=False, quoting=csv.QUOTE_MINIMAL)
