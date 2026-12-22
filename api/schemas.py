"""Pydantic request/response contract cho API MrCheck (plan I.2).

`span` trong mỗi issue là cặp `[start, end)` theo chỉ số ký tự Python trong
`original_text` của cùng response — cùng quy ước `sent_spans` của schema I.3.
Phép chèn dùng span rỗng `[i, i)`; phép xóa có `right` rỗng.
`application=verbatim` dùng đúng replacement/whitespace cho edit H1; mặc định
`tokens` giữ quy tắc token-diff của các pipeline hiện có.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field, field_validator, model_validator

Lang = Literal["vi", "en"]
Category = Literal["spelling", "grammar"]

MAX_TEXT_CHARS = 6000

CATEGORY_LABELS: dict[str, str] = {
    "spelling": "Chính tả",
    "grammar": "Ngữ pháp",
}

LANG_LABELS: dict[str, str] = {
    "vi": "Tiếng Việt",
    "en": "English",
}


class DetectRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)

    @model_validator(mode="after")
    def validate_text_not_blank(self) -> "DetectRequest":
        if not self.text.strip():
            raise ValueError("text không được để trống")
        return self


class DetectResponse(BaseModel):
    lang: Lang
    lang_label: str
    word_count: int


class WordImportResponse(BaseModel):
    text: str
    title: str
    word_count: int = Field(ge=0)


class CheckRequest(DetectRequest):
    lang: Lang | None = None
    vi_mode: Literal["rerank8", "gector", "edit_logistic", "edit_qwen", "edit_llm_context"] = "edit_qwen"
    vi_grammar: bool = True


class GrammarRequest(DetectRequest):
    lang: Lang | None = None


class GrammarMeta(BaseModel):
    status: Literal["complete", "partial", "unavailable", "timeout", "disabled", "not_applicable"]
    message: str
    model: str | None = None
    elapsed_ms: int = Field(default=0, ge=0)
    chunks_total: int = Field(default=0, ge=0)
    chunks_checked: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    rejected_edits: int = Field(default=0, ge=0)
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    failure_reasons: dict[str, int] = Field(default_factory=dict)
    conflict_count: int = Field(default=0, ge=0)


class IssueItem(BaseModel):
    id: str = Field(min_length=1)
    category: Category
    category_label: str = ""
    sentence_index: int = Field(ge=0)
    wrong: str
    right: str
    reason: str = Field(min_length=1)
    span: tuple[int, int]
    application: Literal["tokens", "verbatim"] = "tokens"

    @model_validator(mode="before")
    @classmethod
    def fill_category_label(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get("category_label"):
            category = data.get("category")
            if category in CATEGORY_LABELS:
                data = {**data, "category_label": CATEGORY_LABELS[category]}
        return data

    @field_validator("span")
    @classmethod
    def validate_span(cls, value: tuple[int, int]) -> tuple[int, int]:
        start, end = value
        if start > end or start < 0:
            raise ValueError("span phải là [start, end) với 0 <= start <= end")
        return value


class CheckMeta(BaseModel):
    model: str
    gen_source: str
    elapsed_ms: int = Field(ge=0)
    n_sentences: int = Field(ge=0)
    selector: str | None = None
    calibrated: bool | None = None
    fallback_sentences: int = Field(default=0, ge=0)
    sentence_decisions: list[dict[str, Any]] = Field(default_factory=list)
    qwen_review: dict[str, Any] | None = None
    llm_review: dict[str, Any] | None = None
    grammar: GrammarMeta | None = None


class GrammarResponse(BaseModel):
    original_text: str
    issues: list[IssueItem] = Field(default_factory=list)
    meta: GrammarMeta


class CheckResponse(BaseModel):
    lang: Lang
    lang_label: str
    original_text: str
    corrected_text: str
    word_count: int
    issues: list[IssueItem]
    alternatives: list[IssueItem] = Field(default_factory=list)
    meta: CheckMeta

    @computed_field
    @property
    def issue_counts(self) -> dict[str, int]:
        """Counts by linguistic category, independent of model confidence."""
        return {
            "all": len(self.issues),
            "spelling": sum(issue.category == "spelling" for issue in self.issues),
            "grammar": sum(issue.category == "grammar" for issue in self.issues),
        }
