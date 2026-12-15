"""N-gram overlap checker against bmd1905/error-correction-vi and nrl-ai/vn-spell-correction-train.

Implements Plan V.3.4:
- Indexes normalized sentences and word n-grams from reference training corpora
  (using 64-bit blake2b hashes so 360k+ / 459k+ pairs fit comfortably in RAM).
- Checks candidate Wikipedia paragraphs / sentences for exact or n-gram matches.
- Explicitly logs both checked and unchecked reference sources for reporting.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from vi.data import ViParagraphRecord, normalize_nfc

_WORD_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def _normalize_for_ngram(text: str) -> list[str]:
    return _WORD_TOKEN_RE.findall(normalize_nfc(text).lower())


def _hash64(value: str) -> int:
    return int.from_bytes(hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest(), "little")


def _iter_ngram_hashes(tokens: Sequence[str], n: int) -> Iterable[int]:
    if len(tokens) < n:
        return
    for i in range(len(tokens) - n + 1):
        yield _hash64(" ".join(tokens[i : i + n]))


@dataclass
class OverlapMatch:
    """Overlap hit recorded for a single paragraph."""

    para_id: str
    exact_match: bool
    matched_ngram_count: int
    total_ngrams: int
    matched_sources: list[str] = field(default_factory=list)


@dataclass
class OverlapReport:
    """Summary statistics of n-gram overlap audit (Plan V.3.4)."""

    ngram_size: int
    total_paragraphs: int
    flagged_paragraphs: int
    exact_match_paragraphs: int
    overlap_rate: float
    checked_sources: list[str]
    unchecked_sources: list[str]
    flagged_ids: list[str]
    matches: list[OverlapMatch] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ngram_size": self.ngram_size,
            "total_paragraphs": self.total_paragraphs,
            "flagged_paragraphs": self.flagged_paragraphs,
            "exact_match_paragraphs": self.exact_match_paragraphs,
            "overlap_rate": round(self.overlap_rate, 6),
            "checked_sources": self.checked_sources,
            "unchecked_sources": self.unchecked_sources,
            "flagged_ids": self.flagged_ids,
        }


class ReferenceNGramIndex:
    """Memory-efficient 64-bit hash index of sentences and n-grams per reference source."""

    def __init__(self, ngram_size: int = 8, min_sent_tokens: int = 6) -> None:
        if ngram_size < 2:
            raise ValueError("ngram_size must be >= 2")
        self.ngram_size = ngram_size
        self.min_sent_tokens = min_sent_tokens
        self.source_ngrams: dict[str, set[int]] = {}
        self.source_sentences: dict[str, set[int]] = {}
        self.checked_sources: list[str] = []
        self.unchecked_sources: list[str] = []

    def mark_unchecked(self, source_name: str, reason: str) -> None:
        entry = f"{source_name} ({reason})"
        if entry not in self.unchecked_sources:
            self.unchecked_sources.append(entry)

    def add_texts(self, source_name: str, texts: Iterable[str]) -> int:
        """Index normalized sentences and word n-grams from ``texts`` under ``source_name``."""
        ngrams = self.source_ngrams.setdefault(source_name, set())
        sents = self.source_sentences.setdefault(source_name, set())
        count = 0
        for raw in texts:
            if not raw:
                continue
            tokens = _normalize_for_ngram(str(raw))
            if not tokens:
                continue
            if len(tokens) >= self.min_sent_tokens:
                sents.add(_hash64(" ".join(tokens)))
            for h in _iter_ngram_hashes(tokens, self.ngram_size):
                ngrams.add(h)
            count += 1
        if source_name not in self.checked_sources:
            self.checked_sources.append(source_name)
        return count

    def add_csv_file(
        self,
        source_name: str,
        csv_path: str | Path,
        columns: Sequence[str] = ("correct_text", "error_text"),
        max_rows: int | None = None,
    ) -> int:
        """Stream a reference CSV (e.g. ``bmd1905/error-correction-vi/vi_processed.csv``)."""
        path = Path(csv_path)
        if not path.exists():
            self.mark_unchecked(source_name, f"missing file: {path}")
            return 0

        def _iter_col_texts() -> Iterable[str]:
            with path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row_idx, row in enumerate(reader):
                    if max_rows is not None and row_idx >= max_rows:
                        break
                    for col in columns:
                        val = row.get(col)
                        if val:
                            yield val

        return self.add_texts(source_name, _iter_col_texts())

    def add_jsonl_file(
        self,
        source_name: str,
        jsonl_path: str | Path,
        keys: Sequence[str] = ("target", "input", "text"),
        max_rows: int | None = None,
    ) -> int:
        """Stream a reference JSONL (e.g. ``nrl-ai/vn-spell-correction-train/train.jsonl``)."""
        path = Path(jsonl_path)
        if not path.exists():
            self.mark_unchecked(source_name, f"missing file: {path}")
            return 0

        def _iter_jsonl_texts() -> Iterable[str]:
            with path.open("r", encoding="utf-8") as fh:
                for row_idx, line in enumerate(fh):
                    if max_rows is not None and row_idx >= max_rows:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    for k in keys:
                        val = obj.get(k)
                        if val:
                            yield str(val)

        return self.add_texts(source_name, _iter_jsonl_texts())

    def add_hf_dataset(
        self,
        repo_id: str,
        filename: str,
        columns: Sequence[str],
        max_rows: int | None = None,
    ) -> int:
        """Download (or read from HF cache) and index a dataset file from Hugging Face Hub."""
        source_name = f"{repo_id}/{filename}"
        try:
            from huggingface_hub import hf_hub_download

            local_path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
        except Exception as exc:  # pragma: no cover - network/cache dependent
            self.mark_unchecked(source_name, f"hf download error: {exc}")
            return 0

        if filename.endswith(".csv"):
            return self.add_csv_file(source_name, local_path, columns=columns, max_rows=max_rows)
        if filename.endswith(".jsonl"):
            return self.add_jsonl_file(source_name, local_path, keys=columns, max_rows=max_rows)
        self.mark_unchecked(source_name, "unsupported file extension")
        return 0

    def check_paragraph(self, record: ViParagraphRecord, min_ngram_hits: int = 1) -> OverlapMatch:
        """Check one ``ParagraphRecord`` (full text and its sentences) against the index."""
        tokens = _normalize_for_ngram(record.text)
        ngrams = list(_iter_ngram_hashes(tokens, self.ngram_size))

        sent_hashes: list[int] = []
        for s, e in record.sent_spans:
            stoks = _normalize_for_ngram(record.text[s:e])
            if len(stoks) >= self.min_sent_tokens:
                sent_hashes.append(_hash64(" ".join(stoks)))
        if len(tokens) >= self.min_sent_tokens:
            sent_hashes.append(_hash64(" ".join(tokens)))

        exact_hit = False
        matched_ngrams = 0
        matched_sources: list[str] = []

        for src in self.checked_sources:
            src_hit = False
            src_sents = self.source_sentences.get(src, set())
            src_ngs = self.source_ngrams.get(src, set())

            if any(sh in src_sents for sh in sent_hashes):
                exact_hit = True
                src_hit = True

            hits_here = sum(1 for h in ngrams if h in src_ngs)
            if hits_here >= min_ngram_hits:
                matched_ngrams = max(matched_ngrams, hits_here)
                src_hit = True

            if src_hit:
                matched_sources.append(src)

        return OverlapMatch(
            para_id=record.para_id,
            exact_match=exact_hit,
            matched_ngram_count=matched_ngrams,
            total_ngrams=len(ngrams),
            matched_sources=matched_sources,
        )

    def check_records(
        self,
        records: Sequence[ViParagraphRecord],
        min_ngram_hits: int = 1,
    ) -> OverlapReport:
        """Audit all ``records`` and produce an ``OverlapReport``."""
        matches: list[OverlapMatch] = []
        flagged_ids: list[str] = []
        exact_count = 0

        for rec in records:
            m = self.check_paragraph(rec, min_ngram_hits=min_ngram_hits)
            if m.exact_match or m.matched_ngram_count >= min_ngram_hits:
                matches.append(m)
                flagged_ids.append(rec.para_id)
                if m.exact_match:
                    exact_count += 1

        total = len(records)
        rate = (len(flagged_ids) / total) if total else 0.0
        return OverlapReport(
            ngram_size=self.ngram_size,
            total_paragraphs=total,
            flagged_paragraphs=len(flagged_ids),
            exact_match_paragraphs=exact_count,
            overlap_rate=rate,
            checked_sources=list(self.checked_sources),
            unchecked_sources=list(self.unchecked_sources),
            flagged_ids=flagged_ids,
            matches=matches,
        )


def filter_overlapping_records(
    records: Sequence[ViParagraphRecord],
    index: ReferenceNGramIndex,
    min_ngram_hits: int = 1,
) -> tuple[list[ViParagraphRecord], OverlapReport]:
    """Return ``(clean_non_overlapping_records, overlap_report)``."""
    report = index.check_records(records, min_ngram_hits=min_ngram_hits)
    flagged = set(report.flagged_ids)
    kept = [rec for rec in records if rec.para_id not in flagged]
    return kept, report


__all__ = [
    "OverlapMatch",
    "OverlapReport",
    "ReferenceNGramIndex",
    "filter_overlapping_records",
]
