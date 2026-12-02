from common.pool_diagnostics import diagnose_candidate_pool
from common.schema import CandidateRecord


def make_candidate(sent_id, text, gen_source):
    return CandidateRecord(
        para_id="p1",
        sent_id=sent_id,
        source_text=f"Source {sent_id}.",
        candidate_text=text,
        gen_source=gen_source,
    )


def test_basic_diagnostics():
    pool = {
        0: [
            make_candidate(0, "Source 0.", "original"),
            make_candidate(0, "Candidate 0.", "t5"),
        ],
        1: [
            make_candidate(1, "Source 1.", "original"),
        ],
    }

    result = diagnose_candidate_pool(pool)

    assert result.sentence_count == 2
    assert result.total_candidates == 3
    assert result.average_candidates == 1.5
    assert result.original_only_sentences == 1
    assert result.original_only_ratio == 0.5
    assert result.duplicate_candidates == 0
    assert result.filtered_candidates == 0
    assert result.sentences_without_generated_candidates == 1


def test_detect_duplicate_candidates():
    pool = {
        0: [
            make_candidate(0, "Source 0.", "original"),
            make_candidate(0, "Candidate.", "t5"),
            make_candidate(0, "Candidate.", "gector"),
        ]
    }

    result = diagnose_candidate_pool(pool)

    assert result.duplicate_candidates == 1


def test_filtered_candidate_count():
    original_pool = {
        0: [
            make_candidate(0, "Source 0.", "original"),
            make_candidate(0, "Candidate.", "t5"),
        ]
    }

    filtered_pool = {
        0: [original_pool[0][0]]
    }

    result = diagnose_candidate_pool(
        original_pool,
        filtered_pool,
    )

    assert result.filtered_candidates == 1
    assert result.sentences_without_generated_candidates == 1


def test_explicit_filtered_counts():
    pool = {
        0: [make_candidate(0, "Source 0.", "original")]
    }

    result = diagnose_candidate_pool(
        pool,
        pool,
        filtered_counts={0: 3},
    )

    assert result.filtered_candidates == 3


def test_empty_pool():
    result = diagnose_candidate_pool({})

    assert result.sentence_count == 0
    assert result.total_candidates == 0
    assert result.average_candidates == 0.0
    assert result.original_only_ratio == 0.0


def test_mismatched_sentence_ids_raise():
    original_pool = {
        0: [make_candidate(0, "Source 0.", "original")]
    }

    filtered_pool = {
        1: [make_candidate(1, "Source 1.", "original")]
    }

    try:
        diagnose_candidate_pool(original_pool, filtered_pool)
        assert False
    except ValueError:
        pass