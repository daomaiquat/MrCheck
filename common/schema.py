from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoiseSlot(StrictModel):
    pos: int = Field(ge=0)
    type: str = Field(min_length=1)
    level: str = Field(min_length=1)
    template: str = Field(min_length=1)
    gold: str


class ParagraphRecord(StrictModel):
    para_id: str = Field(min_length=1)
    lang: Literal["vi", "en"]
    text: str
    split: Literal["tune", "final"]
    origin: str = Field(min_length=1)
    sent_spans: list[tuple[int, int]]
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
            if slot.pos > len(self.text):
                raise ValueError("Noise slot position exceeds paragraph length")

        return self


class CandidateRecord(StrictModel):
    para_id: str = Field(min_length=1)
    sent_id: int = Field(ge=0)
    source_text: str
    candidate_text: str
    gen_source: str = Field(min_length=1)
    beam_rank: int | None = Field(default=None, ge=0)
    seq_logp: float | None = None
    logp_tok: float | None = None
    pll_tok: float | None = None


class SelectionItem(StrictModel):
    sent_id: int = Field(ge=0)
    chosen: str
    reason: str = Field(min_length=1)
    n_filtered: int = Field(ge=0)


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
