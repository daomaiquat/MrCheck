"""Shared schema, NFC normalization, offset sentence splitter, and JSONL helpers for vi/data.

Conforms to Section I.3 and I.4 of ``plan_v2.md``.
"""

from __future__ import annotations

import difflib
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


from common.schema import NoiseSlot, ParagraphRecord, SCHEMA_VERSION
from common.sentence_splitter import split_sentences_with_spans
from common.text_normalizer import normalize_nfc
from vi.data.schema import VALID_SPLITS, ViParagraphRecord, parse_prepared_paragraph

_TOKEN_SPAN_RE = re.compile(r"\S+")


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
) -> ViParagraphRecord:
    """Create and validate a ``ParagraphRecord`` from NFC-normalized text."""
    text_nfc = normalize_nfc(text)
    sent_spans = splitter_fn(text_nfc)
    return parse_prepared_paragraph({
        "para_id": para_id,
        "lang": lang,
        "text": text_nfc,
        "split": split,
        "origin": origin,
        "sent_spans": sent_spans,
        "noise_slots": list(noise_slots or []),
    })


def write_paragraphs_jsonl(
    records: Iterable[ViParagraphRecord],
    output_path: str | Path,
) -> int:
    """Validate and write ``ParagraphRecord`` items as UTF-8 JSONL."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            validated = parse_prepared_paragraph(rec.model_dump())
            fh.write(json.dumps(validated.model_dump(mode="json"), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_paragraphs_jsonl(input_path: str | Path) -> list[ViParagraphRecord]:
    """Read and validate a ``paragraphs.jsonl`` file."""
    path = Path(input_path)
    records: list[ViParagraphRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(parse_prepared_paragraph(json.loads(line)))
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
    import requests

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
    "ViParagraphRecord",
    "normalize_nfc",
    "split_sentences_with_spans",
    "apply_span_replacements",
    "build_paragraph_record",
    "write_paragraphs_jsonl",
    "read_paragraphs_jsonl",
    "diff_text_to_slots",
    "download_file_with_retry",
]
