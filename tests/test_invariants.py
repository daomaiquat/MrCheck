import pytest

from common.invariants import (
    validate_candidate_pool,
    validate_selection,
    validate_paragraph_selection,
)
from common.schema import CandidateRecord


def make_candidate(sent_id, source, candidate, gen_source):
    return CandidateRecord(
        para_id="p1",
        sent_id=sent_id,
        source_text=source,
        candidate_text=candidate,
        gen_source=gen_source,
    )


@pytest.fixture
def pool():
    return {
        0: [
            make_candidate(0, "I has a cat.", "I has a cat.", "original"),
            make_candidate(0, "I has a cat.", "I have a cat.", "t5"),
        ],
        1: [
            make_candidate(1, "It is small.", "It is small.", "original"),
        ],
    }


def test_valid_candidate_pool(pool):
    validate_candidate_pool(pool)


def test_missing_original_raises(pool):
    pool[0] = pool[0][1:]

    with pytest.raises(ValueError, match="exactly one original"):
        validate_candidate_pool(pool)


def test_duplicate_candidate_raises(pool):
    pool[0].append(pool[0][1])

    with pytest.raises(ValueError, match="Duplicate"):
        validate_candidate_pool(pool)


def test_inconsistent_source_raises(pool):
    pool[0][1].source_text = "Different source."

    with pytest.raises(ValueError, match="inconsistent source"):
        validate_candidate_pool(pool)


def test_valid_selection(pool):
    selected = {
        0: pool[0][1],
        1: pool[1][0],
    }

    validate_selection(pool, selected, change_budget=1)


def test_missing_sentence_selection_raises(pool):
    with pytest.raises(ValueError, match="sentence IDs"):
        validate_selection(pool, {0: pool[0][0]})


def test_candidate_outside_pool_raises(pool):
    external = make_candidate(
        0,
        "I has a cat.",
        "I own a cat.",
        "t5",
    )

    with pytest.raises(ValueError, match="does not belong"):
        validate_selection(
            pool,
            {0: external, 1: pool[1][0]},
        )


def test_change_budget_exceeded_raises(pool):
    selected = {
        0: pool[0][1],
        1: pool[1][0],
    }

    with pytest.raises(ValueError, match="exceeds change budget"):
        validate_selection(pool, selected, change_budget=0)


def test_negative_budget_raises(pool):
    with pytest.raises(ValueError, match="non-negative"):
        validate_selection(
            pool,
            {0: pool[0][0], 1: pool[1][0]},
            change_budget=-1,
        )


def test_validate_paragraph_selection(pool):
    selected = {
        0: pool[0][1],
        1: pool[1][0],
    }

    validate_paragraph_selection(pool, selected, change_budget=1)