import math
import pytest
from vi.data.schema import CandidateRecord, ParagraphRecord, validate_selection


def test_exchange_schema_rejects_coerced_text_and_missing_coverage():
    with pytest.raises(ValueError, match="text must be a string"):
        ParagraphRecord.from_dict({"para_id": "p", "lang": "vi", "text": 123,
                                   "split": "tune", "origin": "test", "sent_spans": [[0, 3]]})
    record = ParagraphRecord("p", "vi", "Mất chữ. Còn chữ.", "tune", "test", [[9, 16]])
    with pytest.raises(ValueError):
        record.validate_exchange()


def test_original_candidate_integrity_and_finite_scores():
    record = CandidateRecord("p", 0, "Câu gốc.", "Câu gốc.", "original", 0, -1, -1, -1)
    record.validate()
    record.candidate_text = "Bị đổi."
    with pytest.raises(ValueError, match="preserve"):
        record.validate()
    record.candidate_text = record.source_text
    record.pll_tok = math.nan
    with pytest.raises(ValueError, match="finite"):
        record.validate()


def test_selection_order_and_flag_contract():
    row = {"para_id": "p", "selections": [{"sent_id": 0, "chosen": "Câu gốc.",
            "reason": "original", "n_filtered": 0}], "flags": []}
    validate_selection(row)
    row["selections"][0]["sent_id"] = 1
    with pytest.raises(ValueError, match="ordered"):
        validate_selection(row)
