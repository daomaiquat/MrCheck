"""Schema I.3. Train records are internal data-preparation records only."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import unicodedata
import math

SCHEMA_VERSION = "I.3"
VALID_SPLITS = frozenset({"tune", "final", "train"})

def normalize_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)

@dataclass
class NoiseSlot:
    """Single injected or annotated error slot in a paragraph (Plan I.3)."""

    pos: list[int]
    type: str
    level: str
    template: str
    gold: str
    gold_alts: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = {
            "pos": [int(self.pos[0]), int(self.pos[1])],
            "type": self.type,
            "level": self.level,
            "template": self.template,
            "gold": self.gold,
        }
        if self.gold_alts is not None:
            data["gold_alts"] = self.gold_alts
        return data

    def validate(self, text: str) -> None:
        if len(self.pos) != 2:
            raise ValueError(f"noise_slot.pos must have length 2, got {self.pos}")
        start, end = self.pos
        if not (type(start) is int and type(end) is int and 0 <= start <= end <= len(text)):
            raise ValueError(
                f"noise_slot.pos {self.pos} out of bounds for text length {len(text)}"
            )
        if any(not isinstance(value, str) for value in (self.type, self.level, self.template, self.gold)):
            raise ValueError("Noise slot fields must be strings")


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
        from common.paragraph_merger import validate_spans
        validate_spans(self.text, self.sent_spans)

    def validate_exchange(self) -> None:
        """Reject internal train records at the evaluation interchange boundary."""
        self.validate()
        if self.split not in {"tune", "final"}:
            raise ValueError("Schema I.3 exchange split must be tune/final")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParagraphRecord":
        for key in ("para_id", "lang", "text", "split", "origin"):
            if not isinstance(data.get(key), str):
                raise ValueError(f"{key} must be a string")
        slots = [
            NoiseSlot(
                pos=list(item["pos"]),
                type=str(item["type"]),
                level=str(item["level"]),
                template=str(item["template"]),
                gold=str(item["gold"]),
                gold_alts=[str(alt) for alt in item["gold_alts"]] if item.get("gold_alts") is not None else None,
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


@dataclass
class CandidateRecord:
    para_id: str
    sent_id: int
    source_text: str
    candidate_text: str
    gen_source: str
    beam_rank: int
    seq_logp: float
    logp_tok: float
    pll_tok: float

    def validate(self):
        if any(not isinstance(v, str) or not v.strip() for v in
               (self.para_id, self.source_text, self.candidate_text, self.gen_source)):
            raise ValueError("Candidate text and IDs must be non-empty strings")
        for value in (self.sent_id, self.beam_rank):
            if type(value) is not int or value < 0:
                raise ValueError("Candidate indices must be non-negative integers")
        if any(type(v) not in (int, float) or not math.isfinite(v)
               for v in (self.seq_logp, self.logp_tok, self.pll_tok)):
            raise ValueError("Candidate scores must be finite numbers")
        if self.gen_source == "original" and self.source_text != self.candidate_text:
            raise ValueError("Original candidate must preserve source text exactly")


def validate_selection(data):
    if not isinstance(data.get("para_id"), str) or not data["para_id"]:
        raise ValueError("selection.para_id required")
    if not isinstance(data.get("selections"), list) or not isinstance(data.get("flags"), list):
        raise ValueError("selection.selections and flags must be lists")
    for i, item in enumerate(data["selections"]):
        if item.get("sent_id") != i:
            raise ValueError("Selection positions must be complete and ordered")
        if not isinstance(item.get("chosen"), str) or not item["chosen"].strip():
            raise ValueError("Selection chosen text must be non-empty")
        if not isinstance(item.get("reason"), str) or not item["reason"]:
            raise ValueError("Selection reason required")
        if type(item.get("n_filtered")) is not int or item["n_filtered"] < 0:
            raise ValueError("Selection n_filtered must be non-negative integer")
    for flag in data["flags"]:
        if not all(key in flag for key in ("type", "span", "evidence")):
            raise ValueError("Flag needs type, span, evidence")
