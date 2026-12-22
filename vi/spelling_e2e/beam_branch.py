"""Independent BMD beams, structural alignment and conservative content checks."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import asdict

from vi.spelling_e2e.edit_ops import beam_alignment

NUMBER = re.compile(r"\d+(?:[.,:/-]\d+)*%?")
SYMBOL = re.compile(r"[%$€₫¥+=@#]")
WORD = re.compile(r"[^\W\d_]+")
TIME = re.compile(
    r"\b(?:ngày mai|ngày kia|hôm nay|hôm qua|tối nay|sáng nay|chiều nay|"
    r"tuần (?:này|sau|trước)|tháng (?:này|sau|trước)|năm (?:nay|sau|trước)|"
    r"(?:thứ|ngày|tháng|năm)\s+\d+)\b", re.IGNORECASE,
)


def protected_names(text: str) -> list[tuple[str, ...]]:
    """Unicode-aware capitalized words; no broad code-point ranges for case.

    Protect multiword names even at sentence start, and single capitalized
    words away from start. NFC here is only for comparison, never edit offsets.
    """
    text = unicodedata.normalize("NFC", text)
    words = list(WORD.finditer(text))
    names = []
    run = []
    previous_end = 0
    for index, match in enumerate(words):
        word = match.group()
        capitalized = word[0].isupper()
        if not capitalized or (run and text[previous_end:match.start()].strip()):
            if len(run) > 1:
                names.append(tuple(run))
            run = []
        if capitalized:
            run.append(word.casefold())
            if index or (word.isupper() and len(word) > 1):
                names.append((word.casefold(),))
        previous_end = match.end()
    if len(run) > 1:
        names.append(tuple(run))
    return list(dict.fromkeys(names))


def _name_count(text: str, name: tuple[str, ...]) -> int:
    words = tuple(WORD.findall(unicodedata.normalize("NFC", text).casefold()))
    return sum(words[i:i + len(name)] == name for i in range(len(words) - len(name) + 1))


def content_flags(source: str, candidate: str) -> tuple[str, ...]:
    """Heuristics, not semantic correctness labels. Run again after composition.

    Names include capitalized words away from sentence start and multiword names.
    A substantive final token disappearing raises a tail warning, even with EOS.
    """
    # Comparison only: normalize combining marks before counting words or names.
    source = unicodedata.normalize("NFC", source)
    candidate = unicodedata.normalize("NFC", candidate)
    flags = []
    for label, pattern in (("number_changed", NUMBER), ("symbol_changed", SYMBOL)):
        if Counter(pattern.findall(source)) != Counter(pattern.findall(candidate)):
            flags.append(label)
    if any(_name_count(candidate, name) < _name_count(source, name) for name in protected_names(source)):
        flags.append("name_lost")
    if any(phrase.casefold() not in candidate.casefold() for phrase in TIME.findall(source)):
        flags.append("time_phrase_lost")
    src_words = re.findall(r"\w+", source.casefold())
    dst_words = re.findall(r"\w+", candidate.casefold())
    if len(src_words) >= 4 and len(dst_words) < len(src_words) * 0.65:
        flags.append("large_deletion")
    # Permit a corrected last word. Detect a removed multiword suffix instead.
    if len(src_words) >= 3 and src_words[-2:] != dst_words[-2:]:
        if not set(src_words[-2:]).intersection(dst_words):
            flags.append("tail_lost")
    if source.rstrip().endswith((".", "!", "?", "…")) and not candidate.rstrip().endswith((".", "!", "?", "…", '"', '”')):
        flags.append("sentence_end_lost")
    if not candidate.strip():
        flags.append("empty")
    return tuple(flags)


def analyze_beam(sent_id: int, source: str, beam: dict) -> dict:
    """Keep the beam even if decomposition fails; never invent reusable edits."""
    record = {**beam, "sent_id": sent_id, "groups": [], "alignment_ambiguous": False,
              "decomposition_reason": None, "rebuilds_beam": False}
    try:
        groups, ambiguous = beam_alignment(sent_id, source, beam["text"])
        record.update(groups=[asdict(group) for group in groups],
                      alignment_ambiguous=ambiguous, rebuilds_beam=True)
    except ValueError as exc:
        record["decomposition_reason"] = str(exc)
    flags = content_flags(source, beam["text"])
    if beam.get("hits_generation_limit"):
        flags += ("generation_limit",)
    record["content_flags"] = flags
    record["structurally_valid"] = bool(beam["text"].strip()) and not any(
        unicodedata.category(c) == "Cc" and not c.isspace() for c in beam["text"]
    )
    if not record["structurally_valid"]:
        record["groups"] = []
        record["decomposition_reason"] = "Empty beam or invalid control characters"
    return record
