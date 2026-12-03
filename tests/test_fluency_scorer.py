import pytest

from common.schema import CandidateRecord
from en.fluency_scorer import FluencyScorer


def test_scorer_initialization():
    scorer = FluencyScorer()

    assert scorer.model is None
    assert scorer.tokenizer is None
    assert scorer.device.type in {"cuda", "cpu"}


def test_empty_input():
    scorer = FluencyScorer()

    result = scorer.score("")

    assert result["seq_logp"] == 0.0
    assert result["logp_tok"] is None
    assert result["perplexity"] is None
    assert result["token_count"] == 0


def test_whitespace_input():
    scorer = FluencyScorer()

    result = scorer.score("   ")

    assert result["token_count"] == 0


def test_reject_non_string_input():
    scorer = FluencyScorer()

    with pytest.raises(TypeError):
        scorer.score(None)


def test_score_records(monkeypatch):
    scorer = FluencyScorer()

    monkeypatch.setattr(
        scorer,
        "score",
        lambda text: {
            "seq_logp": -10.0,
            "logp_tok": -2.0,
            "perplexity": 7.389,
            "token_count": 5,
        },
    )

    records = [
        CandidateRecord(
            para_id="p001",
            sent_id=0,
            source_text="This are a test.",
            candidate_text="This is a test.",
            gen_source="t5",
            beam_rank=0,
        )
    ]

    results = scorer.score_records(records)

    assert len(results) == 1
    assert results[0].seq_logp == -10.0
    assert results[0].logp_tok == -2.0
    assert results[0].candidate_text == "This is a test."
    assert records[0].seq_logp is None


def test_score_records_empty():
    scorer = FluencyScorer()

    assert scorer.score_records([]) == []