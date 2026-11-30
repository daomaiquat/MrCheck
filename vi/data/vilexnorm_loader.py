"""ViLexNorm loader using official val (TUNE) and test (FINAL) splits.

Implements Plan V.3.2:
- Downloads/loads ``dev.csv`` (mapped to ``tune``) and ``test.csv`` (mapped to
  ``final``) from ``ngxtnhi/ViLexNorm``.
- Normalizes ``original`` and ``normalized`` texts to Unicode NFC.
- Aligns word-level normalization pairs to exact character ``noise_slots``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from vi.data import (
    NoiseSlot,
    ParagraphRecord,
    build_paragraph_record,
    diff_text_to_slots,
    download_file_with_retry,
    normalize_nfc,
    split_sentences_with_spans,
    write_paragraphs_jsonl,
)

VILEXNORM_URLS = {
    "tune": "https://raw.githubusercontent.com/ngxtnhi/ViLexNorm/main/data/dev.csv",
    "final": "https://raw.githubusercontent.com/ngxtnhi/ViLexNorm/main/data/test.csv",
    "train": "https://raw.githubusercontent.com/ngxtnhi/ViLexNorm/main/data/train.csv",
}


@dataclass
class ViLexNormEntry:
    """Loaded ViLexNorm sample with full gold text and I.3 paragraph record."""

    record: ParagraphRecord
    gold_text: str


def download_vilexnorm(
    dest_dir: str | Path,
    splits: tuple[str, ...] = ("tune", "final"),
    timeout: int = 45,
) -> dict[str, Path]:
    """Download official ViLexNorm CSV splits if missing."""
    out = Path(dest_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split in splits:
        if split not in VILEXNORM_URLS:
            raise ValueError(f"Unknown ViLexNorm split: {split}")
        filename = "dev.csv" if split == "tune" else ("test.csv" if split == "final" else "train.csv")
        paths[split] = download_file_with_retry(VILEXNORM_URLS[split], out / filename, timeout=timeout)
    return paths


def extract_lexnorm_slots(original: str, normalized: str) -> list[NoiseSlot]:
    """Extract word-level normalization ``NoiseSlot`` spans between ``original`` and ``normalized``."""
    return diff_text_to_slots(
        source_text=original,
        target_text=normalized,
        slot_type="lexnorm",
        level="vilexnorm",
        template="word_norm",
    )


def load_vilexnorm_split(
    csv_path: str | Path,
    split: str,
    splitter_fn: Callable[[str], list[list[int]]] = split_sentences_with_spans,
) -> list[ViLexNormEntry]:
    """Load one ViLexNorm CSV file into validated ``ViLexNormEntry`` objects."""
    if split not in {"tune", "final", "train"}:
        raise ValueError(f"Invalid split: {split}")
    path = Path(csv_path)
    entries: list[ViLexNormEntry] = []

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            orig = normalize_nfc(str(row["original"]))
            norm = normalize_nfc(str(row["normalized"]))
            if not orig.strip():
                continue
            slots = extract_lexnorm_slots(orig, norm)
            rec = build_paragraph_record(
                para_id=f"vilexnorm_{split}_{idx:05d}",
                text=orig,
                split=split,
                origin="vilexnorm",
                noise_slots=slots,
                lang="vi",
                splitter_fn=splitter_fn,
            )
            entries.append(ViLexNormEntry(record=rec, gold_text=norm))
    return entries


def load_vilexnorm_entries(
    data_dir: str | Path,
    include_train: bool = False,
    download_if_missing: bool = False,
    splitter_fn: Callable[[str], list[list[int]]] = split_sentences_with_spans,
) -> list[ViLexNormEntry]:
    """Load ViLexNorm ``dev.csv`` (TUNE) and ``test.csv`` (FINAL)."""
    root = Path(data_dir)
    splits: list[str] = ["tune", "final"] + (["train"] if include_train else [])
    if download_if_missing:
        download_vilexnorm(root, splits=tuple(splits))

    file_map = {
        "tune": root / "dev.csv",
        "final": root / "test.csv",
        "train": root / "train.csv",
    }
    entries: list[ViLexNormEntry] = []
    for split in splits:
        csv_path = file_map[split]
        if not csv_path.exists():
            raise FileNotFoundError(f"ViLexNorm split '{split}' file not found: {csv_path}")
        entries.extend(load_vilexnorm_split(csv_path, split=split, splitter_fn=splitter_fn))
    return entries


def export_vilexnorm_jsonl(
    data_dir: str | Path,
    output_dir: str | Path,
    download_if_missing: bool = False,
) -> dict[str, Path]:
    """Export ViLexNorm TUNE and FINAL splits as schema-I.3 JSONL files."""
    entries = load_vilexnorm_entries(data_dir, download_if_missing=download_if_missing)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "tune": out / "vilexnorm_tune.jsonl",
        "final": out / "vilexnorm_final.jsonl",
    }
    write_paragraphs_jsonl(
        [e.record for e in entries if e.record.split == "tune"], paths["tune"]
    )
    write_paragraphs_jsonl(
        [e.record for e in entries if e.record.split == "final"], paths["final"]
    )
    return paths


__all__ = [
    "VILEXNORM_URLS",
    "ViLexNormEntry",
    "download_vilexnorm",
    "extract_lexnorm_slots",
    "load_vilexnorm_split",
    "load_vilexnorm_entries",
    "export_vilexnorm_jsonl",
]
