"""Internal paragraph records and source invariants for Vietnamese data."""

from typing import Any, Literal

from common.paragraph_merger import validate_spans
from common.schema import ParagraphFields, ParagraphRecord
from common.text_normalizer import normalize_nfc


VALID_SPLITS = frozenset({"train", "tune", "final"})


class TrainingParagraphRecord(ParagraphFields):
    """A Vietnamese preparation paragraph for the internal train split."""

    split: Literal["train"]


ViParagraphRecord = ParagraphRecord | TrainingParagraphRecord


def validate_prepared_text(record: ViParagraphRecord) -> None:
    if record.text != normalize_nfc(record.text):
        raise ValueError(f"Record {record.para_id} text is not NFC normalized")
    validate_spans(record.text, record.sent_spans)


def parse_prepared_paragraph(data: dict[str, Any]) -> ViParagraphRecord:
    """Parse exchange data or a local train paragraph at the preparation boundary."""
    if not isinstance(data, dict):
        raise ValueError("Prepared paragraph must be a JSON object")
    record_type = TrainingParagraphRecord if data.get("split") == "train" else ParagraphRecord
    record = record_type.model_validate(data)
    validate_prepared_text(record)
    return record
