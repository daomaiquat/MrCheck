import pytest
from pydantic import ValidationError

from common.schema import (
    CandidateRecord,
    ParagraphRecord,
    SelectionRecord,
)


def test_valid_paragraph():
    record = ParagraphRecord(
        para_id="p001",
        lang="en",
        text="This is correct. This are wrong.",
        split="tune",
        origin="test",
        sent_spans=[(0, 16), (17, 32)],
    )

    assert record.para_id == "p001"
    assert len(record.sent_spans) == 2


def test_invalid_paragraph_language():
    with pytest.raises(ValidationError):
        ParagraphRecord(
            para_id="p001",
            lang="fr",
            text="Bonjour.",
            split="tune",
            origin="test",
            sent_spans=[(0, 8)],
        )


def test_invalid_sentence_span():
    with pytest.raises(ValidationError):
        ParagraphRecord(
            para_id="p001",
            lang="en",
            text="Hello.",
            split="tune",
            origin="test",
            sent_spans=[(0, 10)],
        )


@pytest.mark.parametrize("pos", [2, [True, 2], [-1, 2], [3, 2], [0, 7]])
def test_invalid_noise_slot_span(pos):
    with pytest.raises(ValidationError):
        ParagraphRecord.model_validate({
            "para_id": "p001", "lang": "vi", "text": "Hello.", "split": "tune",
            "origin": "test", "sent_spans": [[0, 6]],
            "noise_slots": [{"pos": pos, "type": "spell", "level": "A",
                             "template": "test", "gold": ""}],
        })


def test_valid_candidate():
    record = CandidateRecord(
        para_id="p001",
        sent_id=0,
        source_text="This are wrong.",
        candidate_text="This is wrong.",
        gen_source="t5",
        beam_rank=0,
        seq_logp=-2.5,
    )

    assert record.candidate_text == "This is wrong."


def test_valid_selection():
    record = SelectionRecord(
        para_id="p001",
        selections=[
            {
                "sent_id": 0,
                "chosen": "This is correct.",
                "reason": "best_score",
                "n_filtered": 1,
            }
        ],
    )

    assert len(record.selections) == 1


def test_reject_unknown_field():
    with pytest.raises(ValidationError):
        CandidateRecord(
            para_id="p001",
            sent_id=0,
            source_text="Hello.",
            candidate_text="Hello.",
            gen_source="original",
            unknown_field="unexpected",
        )
