from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictInt, model_validator


SCHEMA_VERSION = "I.3"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoiseSlot(StrictModel):
    """An edit at a half-open character span in the paragraph text."""

    pos: list[StrictInt] = Field(min_length=2, max_length=2)
    type: str = Field(min_length=1)
    level: str = Field(min_length=1)
    template: str = Field(min_length=1)
    gold: str
    gold_alts: list[str] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def validate_pos(self):
        start, end = self.pos
        if not 0 <= start <= end:
            raise ValueError("Invalid noise slot span")
        return self

    def validate_bounds(self, text: str) -> None:
        start, end = self.pos
        if not 0 <= start <= end <= len(text):
            raise ValueError("Noise slot span exceeds paragraph length")


class ParagraphFields(StrictModel):
    """Fields shared by exchange paragraphs and internal preparation records."""

    para_id: str = Field(min_length=1)
    lang: Literal["vi", "en"]
    text: str
    split: str
    origin: str = Field(min_length=1)
    sent_spans: list[tuple[StrictInt, StrictInt]]
    noise_slots: list[NoiseSlot] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_spans(self):
        previous_end = 0

        for start, end in self.sent_spans:
            if not (0 <= start < end <= len(self.text)):
                raise ValueError("Invalid sentence span")

            if start < previous_end:
                raise ValueError("Sentence spans must be ordered and non-overlapping")

            previous_end = end

        for slot in self.noise_slots:
            slot.validate_bounds(self.text)

        return self


class ParagraphRecord(ParagraphFields):
    """Paragraph JSONL shared by the evaluation pipelines."""

    split: Literal["tune", "final"]


class CandidateRecord(StrictModel):
    para_id: str = Field(min_length=1)
    sent_id: int = Field(ge=0)
    source_text: str
    candidate_text: str
    gen_source: str = Field(min_length=1)
    beam_rank: int | None = Field(default=None, ge=0)
    seq_logp: FiniteFloat | None = None
    logp_tok: FiniteFloat | None = None
    pll_tok: FiniteFloat | None = None

    @model_validator(mode="after")
    def validate_original(self):
        if self.gen_source == "original" and self.source_text != self.candidate_text:
            raise ValueError("Original candidate must preserve source text exactly")
        return self


class SelectionItem(StrictModel):
    sent_id: int = Field(ge=0)
    chosen: str
    reason: str = Field(min_length=1)
    n_filtered: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_chosen(self):
        if not self.chosen.strip():
            raise ValueError("Selection chosen text must be non-empty")
        return self


class SelectionFlag(StrictModel):
    type: str = Field(min_length=1)
    span: tuple[int, int]
    evidence: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_span(self):
        start, end = self.span
        if start < 0 or end < start:
            raise ValueError("Invalid flag span")
        return self


class SelectionRecord(StrictModel):
    para_id: str = Field(min_length=1)
    selections: list[SelectionItem]
    flags: list[SelectionFlag] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_order(self):
        if any(item.sent_id != index for index, item in enumerate(self.selections)):
            raise ValueError("Selection positions must be complete and ordered")
        return self
