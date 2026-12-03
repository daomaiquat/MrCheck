import pytest

from common.candidate_pool import build_candidate_pool
from common.constraints import (
    CandidateFeatures,
    ConstraintConfig,
    filter_candidate_pool,
)
from common.schema import CandidateRecord, ParagraphRecord


@pytest.fixture
def paragraph():
    text = "John has 2 cats."
    return ParagraphRecord(
        para_id="p1",
        lang="en",
        text=text,
        split="tune",
        origin="test",
        sent_spans=[(0, len(text))],
    )


@pytest.fixture
def pool(paragraph):
    candidates = [
        CandidateRecord(
            para_id="p1",
            sent_id=0,
            source_text="John has 2 cats.",
            candidate_text="John has 2 cats.",
            gen_source="original",
        ),
        CandidateRecord(
            para_id="p1",
            sent_id=0,
            source_text="John has 2 cats.",
            candidate_text="John has two cats.",
            gen_source="t5",
            beam_rank=0,
        ),
        CandidateRecord(
            para_id="p1",
            sent_id=0,
            source_text="John has 2 cats.",
            candidate_text="Mary has two cats.",
            gen_source="t5",
            beam_rank=1,
        ),
    ]
    return build_candidate_pool(paragraph, candidates)


def test_preserve_original_and_valid_candidate(pool):
    features = {
        (0, "John has two cats."): CandidateFeatures(
            source_entities=("John",),
            candidate_entities=("John",),
            source_numbers=("2",),
            candidate_numbers=("2",),
        ),
        (0, "Mary has two cats."): CandidateFeatures(
            source_entities=("John",),
            candidate_entities=("Mary",),
            source_numbers=("2",),
            candidate_numbers=("2",),
        ),
    }

    result = filter_candidate_pool(
        pool,
        features,
        ConstraintConfig(),
    )

    texts = [item.candidate_text for item in result.pool[0]]

    assert texts == [
        "John has 2 cats.",
        "John has two cats.",
    ]
    assert result.filtered_counts[0] == 1


def test_number_mismatch_is_filtered(pool):
    features = {
        (0, "John has two cats."): CandidateFeatures(
            source_entities=("John",),
            candidate_entities=("John",),
            source_numbers=("2",),
            candidate_numbers=("3",),
        ),
        (0, "Mary has two cats."): CandidateFeatures(
            source_entities=("John",),
            candidate_entities=("Mary",),
            source_numbers=("2",),
            candidate_numbers=("2",),
        ),
    }

    result = filter_candidate_pool(
        pool,
        features,
        ConstraintConfig(),
    )

    assert len(result.pool[0]) == 1
    assert result.pool[0][0].gen_source == "original"


def test_similarity_threshold(pool):
    features = {
        (0, "John has two cats."): CandidateFeatures(
            similarity=0.9,
        ),
        (0, "Mary has two cats."): CandidateFeatures(
            similarity=0.5,
        ),
    }

    result = filter_candidate_pool(
        pool,
        features,
        ConstraintConfig(
            preserve_entities=False,
            preserve_numbers=False,
            min_similarity=0.8,
        ),
    )

    assert len(result.pool[0]) == 2
    assert result.filtered_counts[0] == 1


def test_pll_delta_threshold(pool):
    features = {
        (0, "John has two cats."): CandidateFeatures(
            source_pll=-2.0,
            candidate_pll=-2.5,
        ),
        (0, "Mary has two cats."): CandidateFeatures(
            source_pll=-2.0,
            candidate_pll=-1.0,
        ),
    }

    result = filter_candidate_pool(
        pool,
        features,
        ConstraintConfig(
            preserve_entities=False,
            preserve_numbers=False,
            min_pll_delta=-0.2,
        ),
    )

    assert len(result.pool[0]) == 2
    assert result.filtered_counts[0] == 1


def test_missing_required_feature_raises(pool):
    with pytest.raises(ValueError, match="Missing similarity"):
        filter_candidate_pool(
            pool,
            {},
            ConstraintConfig(
                preserve_entities=False,
                preserve_numbers=False,
                min_similarity=0.8,
            ),
        )


def test_original_is_kept_even_without_features(pool):
    result = filter_candidate_pool(
        pool,
        {},
        ConstraintConfig(
            preserve_entities=False,
            preserve_numbers=False,
        ),
    )

    assert result.pool[0][0].gen_source == "original"