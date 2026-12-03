"""Shared schema, NFC normalization, offset sentence splitter, and JSONL helpers for vi/data.

Conforms to Section I.3 and I.4 of ``plan_v2.md``.
"""

from __future__ import annotations

import difflib
import json
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import requests

SCHEMA_VERSION = "I.3"
VALID_SPLITS = frozenset({"tune", "final", "train"})

_ABBREVIATIONS = frozenset(
    {
        "tp",
        "q",
        "p",
        "h",
        "t",
        "tx",
        "tt",
        "pgs",
        "gs",
        "ts",
        "ths",
        "bs",
        "ks",
        "cn",
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "st",
        "vs",
        "vd",
        "tr",
        "trc",
        "v",
        "vv",
        "v.v",
        "tp.hcm",
    }
)

_BLOCK_RE = re.compile(r"[^\r\n]+")
_PUNCT_RE = re.compile(r"(\.{3}|…|[.!?])([\"'”’\)\]]*)")
_CLOSING_ONLY = frozenset('"\'”’)]')
_TOKEN_SPAN_RE = re.compile(r"\S+")


def normalize_nfc(text: str) -> str:
    """Normalize text to Unicode NFC once at ingestion."""
    return unicodedata.normalize("NFC", text)


def _prev_token_before(block: str, idx: int) -> str:
    j = idx
    while j > 0 and (block[j - 1].isalnum() or block[j - 1] in "._"):
        j -= 1
    return block[j:idx]


def _next_nonspace_char(block: str, idx: int) -> str | None:
    n = len(block)
    while idx < n and block[idx].isspace():
        idx += 1
    return block[idx] if idx < n else None


def split_sentences_with_spans(text: str) -> list[list[int]]:
    """Split ``text`` into sentence character spans ``[start, end]`` using regex.

    Returns exact UTF-8/Python character offsets directly without ``str.find``.
    Handles ellipses, abbreviations (``TP.HCM``, ``PGS.TS.``), decimal/thousand
    numbers (``1.000``, ``3.14``), quotation marks, internal newlines, and
    trailing sentences without ending punctuation.
    """
    if not text or not text.strip():
        return []

    spans: list[list[int]] = []
    for block_match in _BLOCK_RE.finditer(text):
        b_start, b_end = block_match.span()
        block = text[b_start:b_end]
        b_len = len(block)
        cur_start = 0

        for m in _PUNCT_RE.finditer(block):
            punct = m.group(1)
            closing = m.group(2)
            p_start = m.start()
            p_end = m.end()

            # Must be at end of line/block or followed by whitespace (not TP.HCM, 1.000, 3.14)
            if p_end < b_len and not block[p_end].isspace():
                continue

            # Check ellipsis continuation (e.g. "Tôi đang nghĩ... rồi lại thôi.")
            next_ch = _next_nonspace_char(block, p_end)
            if punct in ("...", "…"):
                if next_ch is not None and next_ch.islower():
                    continue

            # Check closing quote followed by lowercase continuation: e.g. '"Đi đi." anh nói.'
            if closing and next_ch is not None and next_ch.islower():
                continue

            # Check abbreviations before single period (e.g. "TP. HCM", "PGS. TS.", "v.v.")
            if punct == ".":
                prev_tok = _prev_token_before(block, p_start).lower().strip(".")
                if prev_tok in _ABBREVIATIONS:
                    continue
                # Single uppercase initial followed by space + uppercase (e.g. "N. V. An")
                if len(prev_tok) == 1 and block[p_start - 1 : p_start].isupper():
                    if next_ch is not None and next_ch.isupper():
                        continue

            # Valid sentence boundary
            s = cur_start
            e = p_end
            while s < e and block[s].isspace():
                s += 1
            while e > s and block[e - 1].isspace():
                e -= 1
            if s < e:
                spans.append([b_start + s, b_start + e])
            cur_start = p_end

        # Trailing segment without terminal punctuation
        s = cur_start
        e = b_len
        while s < e and block[s].isspace():
            s += 1
        while e > s and block[e - 1].isspace():
            e -= 1
        if s < e:
            spans.append([b_start + s, b_start + e])

    return spans


@dataclass
class NoiseSlot:
    """Single injected or annotated error slot in a paragraph (Plan I.3).

    ``gold_alts`` (optional) carries the full multi-reference alternative list
    when the source annotation allows several valid corrections (Plan V.3.1);
    an empty string inside ``gold_alts`` marks deletion as an accepted
    alternative. A slot with ``template="syllable_delete"`` and ``gold=""``
    marks a deletion region whose removal restores the clean text.
    """

    pos: list[int]
    type: str
    level: str
    template: str
    gold: str
    gold_alts: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "pos": [int(self.pos[0]), int(self.pos[1])],
            "type": self.type,
            "level": self.level,
            "template": self.template,
            "gold": self.gold,
        }
        if self.gold_alts is not None:
            data["gold_alts"] = [str(alt) for alt in self.gold_alts]
        return data

    def validate(self, text: str) -> None:
        if len(self.pos) != 2:
            raise ValueError(f"noise_slot.pos must have length 2, got {self.pos}")
        start, end = self.pos
        if not (0 <= start <= end <= len(text)):
            raise ValueError(
                f"noise_slot.pos {self.pos} out of bounds for text length {len(text)}"
            )


@dataclass
class ParagraphRecord:
    """Standard ``paragraphs.jsonl`` record conforming to Plan I.3."""

    para_id: str
    lang: str
    text: str
    split: str
    origin: str
    sent_spans: list[list[int]]
    noise_slots: list[NoiseSlot] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "para_id": self.para_id,
            "lang": self.lang,
            "text": self.text,
            "split": self.split,
            "origin": self.origin,
            "sent_spans": [[int(s), int(e)] for s, e in self.sent_spans],
            "noise_slots": [slot.to_dict() for slot in self.noise_slots],
        }

    def validate(self) -> None:
        if not self.para_id:
            raise ValueError("para_id must be non-empty")
        if self.lang not in {"vi", "en"}:
            raise ValueError(f"Invalid lang: {self.lang}")
        if self.split not in VALID_SPLITS:
            raise ValueError(f"Invalid split: {self.split}")
        if self.text != normalize_nfc(self.text):
            raise ValueError(f"Record {self.para_id} text is not NFC normalized")
        prev_end = 0
        for s, e in self.sent_spans:
            if not (prev_end <= s < e <= len(self.text)):
                raise ValueError(
                    f"Invalid sent_span [{s}, {e}] in {self.para_id} (prev_end={prev_end}, len={len(self.text)})"
                )
            prev_end = e
        if self.text.strip() and not self.sent_spans:
            raise ValueError(f"Non-empty text in {self.para_id} has empty sent_spans")
        for slot in self.noise_slots:
            slot.validate(self.text)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParagraphRecord":
        slots = [
            NoiseSlot(
                pos=list(item["pos"]),
                type=str(item["type"]),
                level=str(item["level"]),
                template=str(item["template"]),
                gold=str(item["gold"]),
                gold_alts=[str(alt) for alt in item["gold_alts"]] if "gold_alts" in item and item["gold_alts"] is not None else None,
            )
            for item in data.get("noise_slots", [])
        ]
        return cls(
            para_id=str(data["para_id"]),
            lang=str(data["lang"]),
            text=str(data["text"]),
            split=str(data["split"]),
            origin=str(data["origin"]),
            sent_spans=[list(span) for span in data["sent_spans"]],
            noise_slots=slots,
        )


def apply_span_replacements(
    clean_text: str,
    planned_edits: Sequence[tuple[int, int, str, str, str, str]],
) -> tuple[str, list[NoiseSlot]]:
    """Apply non-overlapping edits and return ``(noisy_text, noise_slots)`` with exact offsets.

    Each edit tuple is ``(orig_start, orig_end, replacement, slot_type, level, template)``.
    """
    clean_text = normalize_nfc(clean_text)
    sorted_edits = sorted(planned_edits, key=lambda item: (item[0], item[1]))
    parts: list[str] = []
    slots: list[NoiseSlot] = []
    cursor = 0
    out_len = 0

    for orig_start, orig_end, replacement, slot_type, level, template in sorted_edits:
        if orig_start < cursor or orig_end > len(clean_text) or orig_start > orig_end:
            raise ValueError(
                f"Overlapping or out-of-range edit ({orig_start}, {orig_end}) after cursor {cursor}"
            )
        prefix = clean_text[cursor:orig_start]
        parts.append(prefix)
        out_len += len(prefix)

        gold = clean_text[orig_start:orig_end]
        rep_nfc = normalize_nfc(replacement)
        slot_start = out_len
        parts.append(rep_nfc)
        out_len += len(rep_nfc)
        slot_end = out_len

        slots.append(
            NoiseSlot(
                pos=[slot_start, slot_end],
                type=slot_type,
                level=level,
                template=template,
                gold=gold,
            )
        )
        cursor = orig_end

    tail = clean_text[cursor:]
    parts.append(tail)
    noisy_text = normalize_nfc("".join(parts))
    return noisy_text, slots


def build_paragraph_record(
    para_id: str,
    text: str,
    split: str,
    origin: str,
    noise_slots: Sequence[NoiseSlot] | None = None,
    lang: str = "vi",
    splitter_fn: Callable[[str], list[list[int]]] = split_sentences_with_spans,
) -> ParagraphRecord:
    """Create and validate a ``ParagraphRecord`` from NFC-normalized text."""
    text_nfc = normalize_nfc(text)
    sent_spans = splitter_fn(text_nfc)
    rec = ParagraphRecord(
        para_id=para_id,
        lang=lang,
        text=text_nfc,
        split=split,
        origin=origin,
        sent_spans=sent_spans,
        noise_slots=list(noise_slots or []),
    )
    rec.validate()
    return rec


def write_paragraphs_jsonl(
    records: Iterable[ParagraphRecord],
    output_path: str | Path,
) -> int:
    """Validate and write ``ParagraphRecord`` items as UTF-8 JSONL."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            rec.validate()
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_paragraphs_jsonl(input_path: str | Path) -> list[ParagraphRecord]:
    """Read and validate a ``paragraphs.jsonl`` file."""
    path = Path(input_path)
    records: list[ParagraphRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = ParagraphRecord.from_dict(json.loads(line))
            rec.validate()
            records.append(rec)
    return records


def diff_text_to_slots(
    source_text: str,
    target_text: str,
    slot_type: str,
    level: str,
    template: str,
    require_nonempty_span: bool = True,
) -> list[NoiseSlot]:
    """Align token-level diffs between ``source_text`` and ``target_text`` into ``NoiseSlot`` spans.

    Coalesces adjacent swap patterns (e.g. ``insert + equal(<=1 token) + delete``)
    into a single contiguous replacement span such as ``"gỗ bàn" -> "bàn gỗ"``.
    When ``require_nonempty_span`` is True, pure insertions expand to include an
    adjacent anchor token so every slot has ``pos[0] < pos[1]``.
    """
    src_nfc = normalize_nfc(source_text)
    tgt_nfc = normalize_nfc(target_text)
    src_spans = [(m.group(0), m.start(), m.end()) for m in _TOKEN_SPAN_RE.finditer(src_nfc)]
    tgt_tokens = [m.group(0) for m in _TOKEN_SPAN_RE.finditer(tgt_nfc)]
    src_tokens = [tok for tok, _, _ in src_spans]

    matcher = difflib.SequenceMatcher(a=src_tokens, b=tgt_tokens, autojunk=False)
    opcodes = matcher.get_opcodes()

    # Coalesce non-equal chunks separated only by <=1 unchanged token (captures word swaps)
    merged: list[tuple[int, int, int, int]] = []
    idx = 0
    while idx < len(opcodes):
        tag, i1, i2, j1, j2 = opcodes[idx]
        if tag == "equal":
            idx += 1
            continue
        cur_i1, cur_i2, cur_j1, cur_j2 = i1, i2, j1, j2
        while idx + 2 < len(opcodes):
            n_tag, ni1, ni2, nj1, nj2 = opcodes[idx + 1]
            nn_tag, nni1, nni2, nnj1, nnj2 = opcodes[idx + 2]
            if n_tag == "equal" and (ni2 - ni1) <= 1 and nn_tag != "equal":
                cur_i2, cur_j2 = nni2, nnj2
                idx += 2
            else:
                break
        merged.append((cur_i1, cur_i2, cur_j1, cur_j2))
        idx += 1

    slots: list[NoiseSlot] = []
    for i1, i2, j1, j2 in merged:
        inserted = " ".join(tgt_tokens[j1:j2])
        if i1 < i2:
            start = src_spans[i1][1]
            end = src_spans[i2 - 1][2]
            gold = inserted
        elif require_nonempty_span and src_spans:
            # Anchor pure insertion onto the preceding (or following) token for a non-empty span
            if i1 > 0:
                anchor_tok, start, end = src_spans[i1 - 1]
                gold = f"{anchor_tok} {inserted}".strip()
            else:
                anchor_tok, start, end = src_spans[0]
                gold = f"{inserted} {anchor_tok}".strip()
        else:
            anchor = src_spans[i1 - 1][2] if i1 > 0 else 0
            start = anchor
            end = anchor
            gold = inserted
        slots.append(
            NoiseSlot(
                pos=[start, end],
                type=slot_type,
                level=level,
                template=template,
                gold=gold,
            )
        )
    return slots


def download_file_with_retry(
    url: str,
    dest_path: str | Path,
    timeout: int = 45,
    max_retries: int = 4,
) -> Path:
    """Download ``url`` to ``dest_path`` with transient-error retries."""
    dest = Path(dest_path)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            return dest
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts") from last_exc


__all__ = [
    "SCHEMA_VERSION",
    "VALID_SPLITS",
    "NoiseSlot",
    "ParagraphRecord",
    "normalize_nfc",
    "split_sentences_with_spans",
    "apply_span_replacements",
    "build_paragraph_record",
    "write_paragraphs_jsonl",
    "read_paragraphs_jsonl",
    "diff_text_to_slots",
    "download_file_with_retry",
]
