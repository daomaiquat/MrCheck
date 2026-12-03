import pytest

from common.schema import CandidateRecord
from common.scoring import (
    ScoringConfig,
    calculate_margin,
    score_candidate_pool,
)


def make_candidate(text, logp, pll):
    return CandidateRecord(
        para_id="p1",
        sent_id=0,
        source_text="This is a test.",
        candidate_text=text,
        gen_source="original" if text == "This is a test." else "t5",
        logp_tok=logp,
        pll_tok=pll,
    )


@pytest.fixture
def pool():
    return {
        0: [
            make_candidate("This is a test.", -5.0, -4.0),
            make_candidate("This is test.", -3.0, -2.0),
            make_candidate("This are a test.", -7.0, -8.0),
        ]
    }


def test_scores_are_normalized(pool):
    result = score_candidate_pool(
        pool,
        ScoringConfig(logp_weight=0.5, pll_weight=0.5),
    )

    scores = [item.score for item in result[0]]

    assert scores[1] > scores[0] > scores[2]
    assert sum(scores) == pytest.approx(0.0)


def test_single_metric_scoring(pool):
    result = score_candidate_pool(
        pool,
        ScoringConfig(logp_weight=1.0, pll_weight=0.0),
    )

    scores = [item.score for item in result[0]]

    assert scores[1] > scores[0] > scores[2]
    assert all(item.pll_z is None for item in result[0])


def test_missing_required_score_raises(pool):
    pool[0][1].pll_tok = None

    with pytest.raises(ValueError, match="Missing pll_tok"):
        score_candidate_pool(
            pool,
            ScoringConfig(logp_weight=0.5, pll_weight=0.5),
        )


def test_zero_weights_raise(pool):
    with pytest.raises(ValueError, match="At least one"):
        score_candidate_pool(
            pool,
            ScoringConfig(logp_weight=0.0, pll_weight=0.0),
        )


def test_negative_weights_raise(pool):
    with pytest.raises(ValueError, match="non-negative"):
        score_candidate_pool(
            pool,
            ScoringConfig(logp_weight=-0.5, pll_weight=1.0),
        )


def test_constant_scores_return_zero(pool):
    for candidate in pool[0]:
        candidate.logp_tok = -2.0
        candidate.pll_tok = -3.0

    result = score_candidate_pool(
        pool,
        ScoringConfig(logp_weight=0.5, pll_weight=0.5),
    )

    assert all(item.score == 0.0 for item in result[0])


def test_calculate_margin():
    assert calculate_margin(0.8, 0.5) == pytest.approx(0.3)
    assert calculate_margin(0.4, 0.5) == pytest.approx(-0.1)