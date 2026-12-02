import pytest

from common.schema import CandidateRecord
from common.scoring import CandidateScore
from common.selection import (
    SelectionConfig,
    select_candidates,
)


def make_candidate(sent_id, text, source_text, original=False):
    return CandidateRecord(
        para_id="p1",
        sent_id=sent_id,
        source_text=source_text,
        candidate_text=text,
        gen_source="original" if original else "t5",
    )


def make_score(candidate, score):
    return CandidateScore(
        candidate=candidate,
        logp_z=None,
        pll_z=None,
        score=score,
    )


@pytest.fixture
def scored_pool():
    return {
        0: [
            make_score(
                make_candidate(0, "I has a cat.", "I has a cat.", True),
                0.0,
            ),
            make_score(
                make_candidate(0, "I have a cat.", "I has a cat."),
                1.0,
            ),
        ],
        1: [
            make_score(
                make_candidate(1, "It is small.", "It is small.", True),
                0.0,
            ),
            make_score(
                make_candidate(1, "It are small.", "It is small."),
                -1.0,
            ),
        ],
    }


def test_selects_highest_scoring_candidates(scored_pool):
    result = select_candidates(
        scored_pool,
        SelectionConfig(transition_weight=0.0),
    )

    assert result.selected[0].candidate_text == "I have a cat."
    assert result.selected[1].candidate_text == "It is small."
    assert result.changed_count == 1


def test_change_budget_limits_modifications(scored_pool):
    result = select_candidates(
        scored_pool,
        SelectionConfig(
            transition_weight=0.0,
            change_budget=0,
        ),
    )

    assert result.changed_count == 0
    assert result.selected[0].gen_source == "original"
    assert result.selected[1].gen_source == "original"


def test_transition_gain_changes_selection(scored_pool):
    def gain(previous, current):
        if (
            previous.candidate_text == "I have a cat."
            and current.candidate_text == "It is small."
        ):
            return 3.0
        return 0.0

    result = select_candidates(
        scored_pool,
        SelectionConfig(
            transition_weight=1.0,
            change_budget=2,
        ),
        gain_fn=gain,
    )

    assert result.selected[0].candidate_text == "I have a cat."
    assert result.selected[1].candidate_text == "It is small."


def test_missing_gain_function_raises(scored_pool):
    with pytest.raises(ValueError, match="gain_fn is required"):
        select_candidates(
            scored_pool,
            SelectionConfig(transition_weight=1.0),
        )


def test_negative_change_budget_raises(scored_pool):
    with pytest.raises(ValueError, match="non-negative"):
        select_candidates(
            scored_pool,
            SelectionConfig(
                transition_weight=0.0,
                change_budget=-1,
            ),
        )


def test_non_contiguous_sentence_ids_raise():
    with pytest.raises(ValueError, match="contiguous"):
        select_candidates(
            {1: [make_score(
                make_candidate(1, "Hello.", "Hello.", True),
                0.0,
            )]},
            SelectionConfig(transition_weight=0.0),
        )


def test_empty_sentence_pool_raises():
    with pytest.raises(ValueError, match="at least one candidate"):
        select_candidates(
            {0: []},
            SelectionConfig(transition_weight=0.0),
        )


def test_empty_paragraph():
    result = select_candidates(
        {},
        SelectionConfig(transition_weight=0.0),
    )

    assert result.selected == {}
    assert result.total_score == 0.0
    assert result.changed_count == 0