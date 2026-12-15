"""Vietnamese entity, number, date, and unit extractor for multiset constraints.

Week 1 deliverable (TV1): stable interface + working regex/capitalization stub
for TV3 to wire into ``vi/pipeline.py`` and ``common/constraints.py``.
Week 2 Day 2 will plug in ``underthesea`` / ``VnCoreNLP`` NER models behind the
same ``VietnameseNERExtractor`` interface without breaking callers.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

# Date patterns: dd/mm/yyyy, dd-mm-yyyy, "ngày 20 tháng 11 năm 2025", "năm 1970", "tháng 5"
_DATE_RE = re.compile(
    r"\b(?:"
    r"\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?"
    r"|ngày\s+\d{1,2}(?:\s+tháng\s+\d{1,2}(?:\s+năm\s+\d{4})?)?"
    r"|tháng\s+\d{1,2}(?:\s+năm\s+\d{4})?"
    r"|năm\s+\d{4}"
    r")\b",
    flags=re.IGNORECASE,
)

# Numbers + optional units/percentages (e.g. 1.000, 15,5%, 500 kg, 20 triệu đồng)
_NUM_UNIT_RE = re.compile(
    r"\b\d+(?:[.,]\d+)*(?:\s*(?:%|km|m|cm|mm|kg|g|mg|l|ml|triệu|tỷ|nghìn|ngàn|đồng|USD|VND|giờ|phút|giây|tuổi|người))?",
    flags=re.IGNORECASE,
)

# Abbreviations & multi-word capitalized Vietnamese proper names (excluding sentence-initial single word if handled carefully)
_ABBR_ENTITY_RE = re.compile(r"\b(?:TP\.HCM|TPHCM|TP\.?\s*Hà\s*Nội|VN|UBND|BGDĐT|ĐHQG)\b")
_CAP_SEQ_RE = re.compile(
    r"\b[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ]"
    r"[a-zàáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ0-9]*"
    r"(?:\s+[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ]"
    r"[a-zàáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ0-9]*)*"
)


@dataclass(frozen=True)
class EntitySpan:
    """Extracted entity or numeric constraint token."""

    text: str
    label: str  # PER | LOC | ORG | NUM | DATE | CAP_TOKEN | MISC
    start: int
    end: int
    normalized: str


def normalize_entity_value(text: str, label: str = "MISC") -> str:
    """Canonicalize entity/numeric values before multiset comparison (Plan I.6).

    Examples:
        - ``"1.000"`` -> ``"1000"``
        - ``"năm 1970"`` -> ``"1970"``
        - ``"TP.HCM"`` / ``"TPHCM"`` -> ``"tphcm"``
    """
    val = unicodedata.normalize("NFC", text).strip()
    if label == "DATE":
        m_year = re.fullmatch(r"năm\s+(\d{4})", val, flags=re.IGNORECASE)
        if m_year:
            return m_year.group(1)
        return re.sub(r"\s+", " ", val.lower())

    if label == "NUM":
        # Strip thousand separators like 1.000 or 1.200.000, keep decimal comma/dot when single fractional part
        compact = re.sub(r"\s+", "", val.lower())
        m = re.match(r"^(\d+(?:[.,]\d+)*)(.*)$", compact)
        if m:
            num_part, unit_part = m.group(1), m.group(2)
            # Treat dot-separated 3-digit groups (e.g. 1.000, 1.200.000) as thousands separators
            if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", num_part):
                num_part = num_part.replace(".", "")
            return f"{num_part}{unit_part}"
        return compact

    # Proper names / abbreviations
    cleaned = re.sub(r"[.\s]+", "", val.lower()) if "tphcm" in val.lower().replace(".", "") else re.sub(r"\s+", " ", val.lower())
    return cleaned


def _edit_distance_le_one(a: str, b: str) -> bool:
    """Return True if Levenshtein edit distance between ``a`` and ``b`` is <= 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(ca != cb for ca, cb in zip(a, b)) <= 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = diffs = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


class VietnameseNERExtractor:
    """Interface + Week-1 stub for Vietnamese NER + regex constraints.

    Parameters
    ----------
    backend:
        ``"stub"`` (Week 1 regex + capitalized tokens), or ``"underthesea"`` /
        ``"vncorenlp"`` (wired in Week 2).
    """

    def __init__(self, backend: str = "stub") -> None:
        if backend not in {"stub", "underthesea", "vncorenlp"}:
            raise ValueError(f"Unsupported backend: {backend}")
        self.backend = backend

    def extract(self, text: str) -> list[EntitySpan]:
        """Extract entity, date, and numeric spans from ``text``."""
        text_nfc = unicodedata.normalize("NFC", text)
        if not text_nfc.strip():
            return []

        spans: list[EntitySpan] = []
        occupied: list[tuple[int, int]] = []

        def _overlaps(s: int, e: int) -> bool:
            return any(not (e <= os or s >= oe) for os, oe in occupied)

        # 1. Known multi-token/dotted abbreviations
        for m in _ABBR_ENTITY_RE.finditer(text_nfc):
            s, e = m.span()
            if not _overlaps(s, e):
                val = m.group(0)
                spans.append(EntitySpan(val, "LOC", s, e, normalize_entity_value(val, "LOC")))
                occupied.append((s, e))

        # 2. Dates (before generic numbers so "năm 1970" stays DATE)
        for m in _DATE_RE.finditer(text_nfc):
            s, e = m.span()
            if not _overlaps(s, e):
                val = m.group(0)
                spans.append(EntitySpan(val, "DATE", s, e, normalize_entity_value(val, "DATE")))
                occupied.append((s, e))

        # 3. Numbers and units
        for m in _NUM_UNIT_RE.finditer(text_nfc):
            s, e = m.span()
            if not _overlaps(s, e):
                val = m.group(0)
                spans.append(EntitySpan(val, "NUM", s, e, normalize_entity_value(val, "NUM")))
                occupied.append((s, e))

        # 4. Capitalized sequences (multi-word or non-sentence-initial tokens)
        for m in _CAP_SEQ_RE.finditer(text_nfc):
            s, e = m.span()
            if _overlaps(s, e):
                continue
            val = m.group(0)
            # Skip single capitalized word at sentence start to reduce false positives on common words
            if s == 0 and " " not in val:
                continue
            if s >= 2 and text_nfc[s - 2 : s] in {". ", "! ", "? ", "\n"} and " " not in val:
                continue
            spans.append(EntitySpan(val, "CAP_TOKEN", s, e, normalize_entity_value(val, "CAP_TOKEN")))
            occupied.append((s, e))

        spans.sort(key=lambda item: item.start)
        return spans


_DEFAULT_EXTRACTOR = VietnameseNERExtractor(backend="stub")


def extract_entities(text: str, backend: str = "stub") -> list[EntitySpan]:
    """Convenience wrapper returning extracted ``EntitySpan`` objects."""
    extractor = _DEFAULT_EXTRACTOR if backend == "stub" else VietnameseNERExtractor(backend=backend)
    return extractor.extract(text)


def multiset_signature(text: str, backend: str = "stub") -> Counter[tuple[str, str]]:
    """Return normalized ``(label_group, normalized_value)`` multiset for ``text``."""
    entities = extract_entities(text, backend=backend)
    counter: Counter[tuple[str, str]] = Counter()
    for ent in entities:
        group = "NUM_DATE" if ent.label in {"NUM", "DATE"} else "ENTITY"
        counter[(group, ent.normalized)] += 1
    return counter


def preserves_entities(
    source_text: str,
    candidate_text: str,
    paragraph_entities: Sequence[str] | Iterable[str] | None = None,
    backend: str = "stub",
) -> tuple[bool, list[str]]:
    """Check Plan I.6 hard multiset preservation constraint between source and candidate.

    Allows a grounded exception when a candidate entity differs by edit distance <= 1
    AND the candidate's normalized entity appears elsewhere in ``paragraph_entities``.
    """
    src_sig = multiset_signature(source_text, backend=backend)
    cand_sig = multiset_signature(candidate_text, backend=backend)
    if src_sig == cand_sig:
        return True, []

    para_norm = {normalize_entity_value(x) for x in (paragraph_entities or ())}
    missing = src_sig - cand_sig
    extra = cand_sig - src_sig

    # Attempt grounded exception matching for ENTITY items
    reasons: list[str] = []
    extra_pool = list(extra.elements())
    for group, val in missing.elements():
        if group == "ENTITY":
            matched_idx = None
            for idx, (egroup, eval_str) in enumerate(extra_pool):
                if (
                    egroup == "ENTITY"
                    and eval_str in para_norm
                    and _edit_distance_le_one(val, eval_str)
                ):
                    matched_idx = idx
                    break
            if matched_idx is not None:
                extra_pool.pop(matched_idx)
                continue
        reasons.append(f"missing:{group}:{val}")

    for group, val in extra_pool:
        reasons.append(f"extra:{group}:{val}")

    return len(reasons) == 0, reasons


__all__ = [
    "EntitySpan",
    "VietnameseNERExtractor",
    "normalize_entity_value",
    "extract_entities",
    "multiset_signature",
    "preserves_entities",
]
