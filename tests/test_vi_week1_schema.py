import math
import pytest
from common.schema import CandidateRecord, SelectionRecord
from vi.data.schema import parse_prepared_paragraph


def test_vietnamese_preparation_rejects_coerced_text_and_missing_coverage():
    row = {"para_id": "p", "lang": "vi", "text": 123,
           "split": "tune", "origin": "test", "sent_spans": [[0, 3]]}
    with pytest.raises(ValueError, match="valid string"):
        parse_prepared_paragraph(row)
    row.update(text="Mất chữ. Còn chữ.", sent_spans=[[9, 16]])
    with pytest.raises(ValueError, match="outside sentence spans"):
        parse_prepared_paragraph(row)


def test_original_candidate_integrity_and_finite_scores():
    row = {"para_id": "p", "sent_id": 0, "source_text": "Câu gốc.",
           "candidate_text": "Câu gốc.", "gen_source": "original"}
    CandidateRecord.model_validate(row)
    with pytest.raises(ValueError, match="preserve"):
        CandidateRecord.model_validate({**row, "candidate_text": "Bị đổi."})
    with pytest.raises(ValueError, match="finite"):
        CandidateRecord.model_validate({**row, "pll_tok": math.nan})


def test_selection_order_and_flag_contract():
    row = {"para_id": "p", "selections": [{"sent_id": 0, "chosen": "Câu gốc.",
            "reason": "original", "n_filtered": 0}], "flags": []}
    SelectionRecord.model_validate(row)
    row["selections"][0]["sent_id"] = 1
    with pytest.raises(ValueError, match="ordered"):
        SelectionRecord.model_validate(row)
