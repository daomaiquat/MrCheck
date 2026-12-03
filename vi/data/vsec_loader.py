"""VSEC (Vietnamese Spelling Error Corpus) loader with NFC syllable re-alignment.

Implements Plan V.3.1 & V.6:
- Normalizes text and annotations to Unicode NFC.
- Re-aligns syllable annotations by sequential syllable matching against NFC
  text rather than trusting pre-existing indices.
- Performs stratified TUNE/FINAL splitting by error-count stratum (VSEC has no
  official train/dev/test split).
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from vi.data import (
    NoiseSlot,
    ParagraphRecord,
    build_paragraph_record,
    download_file_with_retry,
    normalize_nfc,
    split_sentences_with_spans,
    write_paragraphs_jsonl,
)

VSEC_RAW_URL = "https://raw.githubusercontent.com/VSEC2021/VSEC/main/Dataset/VSEC.jsonl"


@dataclass
class VSECSlotAnnotation:
    """Aligned VSEC error annotation with multi-reference alternatives."""

    pos: list[int]
    current_syllable: str
    alternatives: list[str]


@dataclass
class VSECEntry:
    """Loaded VSEC sentence entry with multi-reference annotations and I.3 record."""

    record: ParagraphRecord
    multi_ref_slots: list[VSECSlotAnnotation]


def download_vsec(dest_path: str | Path, url: str = VSEC_RAW_URL, timeout: int = 45) -> Path:
    """Download ``VSEC.jsonl`` if not already present on disk."""
    return download_file_with_retry(url, dest_path, timeout=timeout)


def align_vsec_annotations(
    text: str,
    annotations: Sequence[dict],
) -> tuple[str, list[NoiseSlot], list[VSECSlotAnnotation]]:
    """Normalize ``text`` to NFC and re-align VSEC syllable annotations sequentially.

    Returns ``(text_nfc, noise_slots, multi_ref_slots)``.
    """
    text_nfc = normalize_nfc(text)
    n = len(text_nfc)
    cursor = 0
    noise_slots: list[NoiseSlot] = []
    multi_refs: list[VSECSlotAnnotation] = []

    for item in annotations:
        syl = normalize_nfc(str(item.get("current_syllable", ""))).strip()
        if not syl:
            continue

        while cursor < n and text_nfc[cursor].isspace():
            cursor += 1

        if text_nfc.startswith(syl, cursor):
            start, end = cursor, cursor + len(syl)
        else:
            # Handle minor spacing/punctuation shifts by searching ahead in a bounded window
            window_end = min(n, cursor + len(syl) + 24)
            m = re.search(re.escape(syl), text_nfc[cursor:window_end])
            if m is not None:
                start = cursor + m.start()
                end = cursor + m.end()
            else:
                # Fallback: strip edge punctuation and match syllable core
                core = syl.strip(".,!?;:\"'()[]{}")
                m_core = (
                    re.search(re.escape(core), text_nfc[cursor:window_end])
                    if core
                    else None
                )
                if m_core is None:
                    raise ValueError(
                        f"Cannot align VSEC syllable {syl!r} near offset {cursor} in {text_nfc!r}"
                    )
                start = cursor + m_core.start()
                end = cursor + m_core.end()

        cursor = end
        is_correct = bool(item.get("is_correct", True))
        full_alts = [normalize_nfc(str(alt)) for alt in item.get("alternative_syllables", [])]
        raw_alts = [alt for alt in full_alts if alt != ""]
        if not is_correct and raw_alts:
            noise_slots.append(
                NoiseSlot(
                    pos=[start, end],
                    type="spell",
                    level="vsec",
                    template="syllable",
                    gold=raw_alts[0],
                    gold_alts=full_alts if len(full_alts) > 1 else None,
                )
            )
            multi_refs.append(
                VSECSlotAnnotation(
                    pos=[start, end],
                    current_syllable=text_nfc[start:end],
                    alternatives=raw_alts,
                )
            )
        elif not is_correct:
            # Empty-alternative annotation (deletion/merge error, e.g. duplicated
            # words or a stray syllable whose only fix is removal). Emitting a
            # deletion slot keeps I.8 honest: without it, a system that correctly
            # removes the syllable is penalized as a false positive at an
            # unannotated position. The slot span absorbs one adjacent space so
            # applying ``gold=""`` reconstructs the clean sentence exactly.
            del_start, del_end = start, end
            if end < n and text_nfc[end].isspace():
                del_end = end + 1
            elif start > 0 and text_nfc[start - 1].isspace():
                del_start = start - 1
            noise_slots.append(
                NoiseSlot(
                    pos=[del_start, del_end],
                    type="spell",
                    level="vsec",
                    template="syllable_delete",
                    gold="",
                )
            )

    return text_nfc, noise_slots, multi_refs


def _error_stratum(n_errors: int) -> str:
    if n_errors == 0:
        return "err_0"
    if n_errors == 1:
        return "err_1"
    if n_errors == 2:
        return "err_2"
    return "err_3plus"


def load_vsec_entries(
    source_path: str | Path,
    tune_ratio: float = 0.5,
    seed: int = 42,
    download_if_missing: bool = False,
    splitter_fn: Callable[[str], list[list[int]]] = split_sentences_with_spans,
) -> list[VSECEntry]:
    """Load VSEC JSONL, re-align annotations after NFC, and assign stratified splits."""
    path = Path(source_path)
    if not path.exists():
        if not download_if_missing:
            raise FileNotFoundError(f"VSEC file not found: {path}")
        download_vsec(path)

    raw_items: list[tuple[int, str, list[NoiseSlot], list[VSECSlotAnnotation]]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text_nfc, slots, multi_refs = align_vsec_annotations(
                obj["text"], obj.get("annotations", [])
            )
            if not text_nfc.strip():
                continue
            raw_items.append((idx, text_nfc, slots, multi_refs))

    # Stratified split by error-count stratum (Plan V.3.1).
    # The stratum key counts *substitution* slots only (template="syllable"):
    # deletion slots (syllable_delete) must not influence stratification, or
    # the TUNE/FINAL assignment locked in split_lock.json would shift.
    by_stratum: dict[str, list[int]] = defaultdict(list)
    for pos_idx, (_, _, slots, _) in enumerate(raw_items):
        n_subs = sum(1 for slot in slots if slot.template == "syllable")
        by_stratum[_error_stratum(n_subs)].append(pos_idx)

    rng = random.Random(seed)
    split_by_idx: dict[int, str] = {}
    for stratum_indices in by_stratum.values():
        shuffled = list(stratum_indices)
        rng.shuffle(shuffled)
        cut = round(len(shuffled) * tune_ratio)
        for i, pos_idx in enumerate(shuffled):
            split_by_idx[pos_idx] = "tune" if i < cut else "final"

    entries: list[VSECEntry] = []
    for pos_idx, (orig_idx, text_nfc, slots, multi_refs) in enumerate(raw_items):
        rec = build_paragraph_record(
            para_id=f"vsec_{orig_idx:05d}",
            text=text_nfc,
            split=split_by_idx[pos_idx],
            origin="vsec",
            noise_slots=slots,
            lang="vi",
            splitter_fn=splitter_fn,
        )
        entries.append(VSECEntry(record=rec, multi_ref_slots=multi_refs))
    return entries


def export_vsec_jsonl(
    source_path: str | Path,
    output_dir: str | Path,
    tune_ratio: float = 0.5,
    seed: int = 42,
    download_if_missing: bool = False,
) -> dict[str, Path]:
    """Load VSEC and write ``vsec_tune.jsonl`` and ``vsec_final.jsonl`` (plus full)."""
    entries = load_vsec_entries(
        source_path=source_path,
        tune_ratio=tune_ratio,
        seed=seed,
        download_if_missing=download_if_missing,
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    records_all = [e.record for e in entries]
    records_tune = [e.record for e in entries if e.record.split == "tune"]
    records_final = [e.record for e in entries if e.record.split == "final"]

    paths = {
        "all": out / "vsec_all.jsonl",
        "tune": out / "vsec_tune.jsonl",
        "final": out / "vsec_final.jsonl",
    }
    write_paragraphs_jsonl(records_all, paths["all"])
    write_paragraphs_jsonl(records_tune, paths["tune"])
    write_paragraphs_jsonl(records_final, paths["final"])
    return paths


__all__ = [
    "VSEC_RAW_URL",
    "VSECSlotAnnotation",
    "VSECEntry",
    "download_vsec",
    "align_vsec_annotations",
    "load_vsec_entries",
    "export_vsec_jsonl",
]
