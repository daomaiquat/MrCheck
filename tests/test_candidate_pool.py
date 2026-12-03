import pytest

from common.candidate_pool import build_candidate_pool
from common.schema import CandidateRecord, ParagraphRecord


@pytest.fixture
def paragraph():
    return ParagraphRecord(
        para_id="p1",
        lang="en",
        text="This are wrong. This is fine.",
        split="tune",
        origin="test",
        sent_spans=[(0, 15), (16, 29)],
    )


def make_candidate(sent_id, source, candidate, rank=0, gen_source="t5"):
    return CandidateRecord(
        para_id="p1",
        sent_id=sent_id,
        source_text=source,
        candidate_text=candidate,
        gen_source=gen_source,
        beam_rank=rank,
    )


def test_original_is_added_when_missing(paragraph):
    candidates = [
        make_candidate(0, "This are wrong.", "This is wrong.")
    ]

    pool = build_candidate_pool(paragraph, candidates)

    assert pool[0][0].gen_source == "original"
    assert pool[0][0].candidate_text == "This are wrong."
    assert pool[0][1].candidate_text == "This is wrong."


def test_original_is_always_first(paragraph):
    candidates = [
        make_candidate(0, "This are wrong.", "This is wrong."),
        make_candidate(
            0, "This are wrong.", "This are wrong.",
            gen_source="original",
        ),
    ]

    pool = build_candidate_pool(paragraph, candidates)

    assert pool[0][0].gen_source == "original"
    assert len(pool[0]) == 2


def test_duplicate_candidates_are_removed(paragraph):
    candidates = [
        make_candidate(0, "This are wrong.", "This is wrong.", 1),
        make_candidate(0, "This are wrong.", "This is wrong.", 0),
    ]

    pool = build_candidate_pool(paragraph, candidates)

    assert len(pool[0]) == 2
    assert pool[0][1].beam_rank == 0


def test_candidates_are_sorted_by_beam_rank(paragraph):
    candidates = [
        make_candidate(0, "This are wrong.", "Candidate B", 2),
        make_candidate(0, "This are wrong.", "Candidate A", 0),
    ]

    pool = build_candidate_pool(paragraph, candidates)

    assert pool[0][1].candidate_text == "Candidate A"
    assert pool[0][2].candidate_text == "Candidate B"


def test_empty_sentence_pool_contains_original(paragraph):
    pool = build_candidate_pool(paragraph, [])

    assert len(pool) == 2
    assert pool[1][0].candidate_text == "This is fine."


def test_mismatched_paragraph_id_raises(paragraph):
    candidate = make_candidate(0, "This are wrong.", "This is wrong.")
    candidate.para_id = "other"

    with pytest.raises(ValueError):
        build_candidate_pool(paragraph, [candidate])


def test_mismatched_source_text_raises(paragraph):
    candidate = make_candidate(0, "Wrong source", "This is wrong.")

    with pytest.raises(ValueError):
        build_candidate_pool(paragraph, [candidate])


def test_multiple_originals_raise(paragraph):
    candidates = [
        make_candidate(
            0, "This are wrong.", "This are wrong.",
            gen_source="original",
        ),
        make_candidate(
            0, "This are wrong.", "This are wrong.",
            gen_source="original",
        ),
    ]

    with pytest.raises(ValueError):
        build_candidate_pool(paragraph, candidates)