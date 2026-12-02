import pytest

from common.constraints import CandidateFeatures, ConstraintConfig
from common.run_template import RunConfig, run_paragraph
from common.schema import CandidateRecord, ParagraphRecord
from common.scoring import ScoringConfig
from common.selection import SelectionConfig


@pytest.fixture
def paragraph():
    return ParagraphRecord(
        para_id="p1",
        lang="en",
        text="I has a cat.",
        split="tune",
        origin="test",
        sent_spans=[(0, 12)],
    )


@pytest.fixture
def candidates():
    return [
        CandidateRecord(
            para_id="p1",
            sent_id=0,
            source_text="I has a cat.",
            candidate_text="I have a cat.",
            gen_source="t5",
            beam_rank=0,
            logp_tok=-1.0,
        ),
        CandidateRecord(
            para_id="p1",
            sent_id=0,
            source_text="I has a cat.",
            candidate_text="I has a cat.",
            gen_source="original",
            logp_tok=-2.0,
        ),
    ]


@pytest.fixture
def config():
    return RunConfig(
        constraints=ConstraintConfig(
            preserve_entities=False,
            preserve_numbers=False,
        ),
        scoring=ScoringConfig(
            logp_weight=1.0,
            pll_weight=0.0,
        ),
        selection=SelectionConfig(
            transition_weight=0.0,
        ),
    )


@pytest.fixture
def features():
    return {
        (0, "I have a cat."): CandidateFeatures(),
        (0, "I has a cat."): CandidateFeatures(),
    }


def test_run_paragraph_selects_candidate(
    paragraph, candidates, features, config
):
    result = run_paragraph(
        paragraph,
        candidates,
        features,
        config,
    )

    assert result.selection.selected[0].candidate_text == "I have a cat."
    assert result.selection.changed_count == 1


def test_run_paragraph_keeps_original_when_no_generated_candidate(
    paragraph, config
):
    original = CandidateRecord(
        para_id="p1",
        sent_id=0,
        source_text="I has a cat.",
        candidate_text="I has a cat.",
        gen_source="original",
        logp_tok=-2.0,
    )

    result = run_paragraph(
        paragraph,
        [original],
        {},
        config,
    )

    assert result.selection.selected[0].gen_source == "original"
    assert result.selection.changed_count == 0


def test_run_paragraph_filters_generated_candidate(
    paragraph, candidates, config
):
    features = {
        (0, "I have a cat."): CandidateFeatures(
            similarity=0.2,
        ),
    }

    restricted_config = RunConfig(
        constraints=ConstraintConfig(
            preserve_entities=False,
            preserve_numbers=False,
            min_similarity=0.8,
        ),
        scoring=config.scoring,
        selection=config.selection,
    )

    result = run_paragraph(
        paragraph,
        candidates,
        features,
        restricted_config,
    )

    assert result.selection.selected[0].gen_source == "original"
    assert result.filtered_counts[0] == 1


def test_run_paragraph_respects_change_budget(
    paragraph, candidates, features, config
):
    restricted_config = RunConfig(
        constraints=config.constraints,
        scoring=config.scoring,
        selection=SelectionConfig(
            transition_weight=0.0,
            change_budget=0,
        ),
    )

    result = run_paragraph(
        paragraph,
        candidates,
        features,
        restricted_config,
    )

    assert result.selection.changed_count == 0
    assert result.selection.selected[0].gen_source == "original"


def test_run_paragraph_requires_gain_function(
    paragraph, candidates, features, config
):
    restricted_config = RunConfig(
        constraints=config.constraints,
        scoring=config.scoring,
        selection=SelectionConfig(
            transition_weight=1.0,
        ),
    )

    with pytest.raises(ValueError, match="gain_fn"):
        run_paragraph(
            paragraph,
            candidates,
            features,
            restricted_config,
        )


def test_run_paragraph_returns_candidate_pools(
    paragraph, candidates, features, config
):
    result = run_paragraph(
        paragraph,
        candidates,
        features,
        config,
    )

    assert 0 in result.candidate_pool
    assert 0 in result.filtered_pool
    assert len(result.candidate_pool[0]) == 2
    assert len(result.filtered_pool[0]) == 2


def test_run_paragraph_preserves_original_when_all_generated_filtered(
    paragraph, candidates, config
):
    features = {
        (0, "I have a cat."): CandidateFeatures(
            similarity=0.1,
        ),
    }

    restricted_config = RunConfig(
        constraints=ConstraintConfig(
            preserve_entities=False,
            preserve_numbers=False,
            min_similarity=0.9,
        ),
        scoring=config.scoring,
        selection=config.selection,
    )

    result = run_paragraph(
        paragraph,
        candidates,
        features,
        restricted_config,
    )

    assert len(result.filtered_pool[0]) == 1
    assert result.selection.selected[0].gen_source == "original"