import pytest
from common.schema import CandidateRecord
from en.pipeline import EnglishPipeline


class FakeGenerator:
    def generate(self, text, **kwargs):
        return ["This is an example sentence.", "This is a sample sentence."]

    def generate_records(
        self,
        para_id,
        sent_id,
        text,
        num_beams=5,
        num_return_sequences=3,
    ):
        return [
            CandidateRecord(
                para_id=para_id,
                sent_id=sent_id,
                source_text=text,
                candidate_text=candidate,
                gen_source="t5",
                beam_rank=rank,
            )
            for rank, candidate in enumerate(
                self.generate(text)[:num_return_sequences]
            )
        ]


class FakeFluencyScorer:
    def score_records(self, records):
        return [
            record.model_copy(
                update={
                    "seq_logp": -10.0 - i,
                    "logp_tok": -2.0 - i,
                }
            )
            for i, record in enumerate(records)
        ]


class FakeEmbeddingModel:
    def similarities(self, source, candidates):
        return [0.95, 0.80]


class FakeNERExtractor:
    def extract(self, text):
        if "Apple" in text:
            return [
                {
                    "text": "Apple",
                    "label": "ORG",
                    "start": 0,
                    "end": 5,
                }
            ]
        return []


def make_pipeline():
    return EnglishPipeline(
        generator=FakeGenerator(),
        fluency_scorer=FakeFluencyScorer(),
        embedding_model=FakeEmbeddingModel(),
        ner_extractor=FakeNERExtractor(),
    )


def test_pipeline_initialization():
    pipeline = make_pipeline()

    assert isinstance(pipeline.generator, FakeGenerator)
    assert isinstance(pipeline.fluency_scorer, FakeFluencyScorer)
    assert isinstance(pipeline.embedding_model, FakeEmbeddingModel)
    assert isinstance(pipeline.ner_extractor, FakeNERExtractor)


def test_process_sentence():
    pipeline = make_pipeline()

    result = pipeline.process_sentence("Apple is a technology company.")

    assert result["source_text"] == "Apple is a technology company."
    assert len(result["candidates"]) == 2

    first = result["candidates"][0]

    assert first["text"] == "This is an example sentence."
    assert first["seq_logp"] == -10.0
    assert first["logp_tok"] == -2.0
    assert first["pll_tok"] is None
    assert first["similarity"] == 0.95
    assert first["entities"] == []

    assert result["source_entities"][0]["text"] == "Apple"


def test_process_empty_sentence():
    pipeline = make_pipeline()

    result = pipeline.process_sentence("   ")

    assert result == {
        "source_text": "   ",
        "candidates": [],
        "source_entities": [],
    }


def test_process_rejects_non_string():
    pipeline = make_pipeline()

    with pytest.raises(TypeError):
        pipeline.process_sentence(123)


def test_process_sentence_with_custom_generation_options():
    pipeline = make_pipeline()

    result = pipeline.process_sentence(
        "This are an example.",
        num_beams=3,
        num_return_sequences=2,
    )

    assert len(result["candidates"]) == 2

def test_process_paragraph_keeps_original_when_it_scores_higher():
    pipeline = make_pipeline()

    result = pipeline.process_paragraph(
        "Apple is a technology company."
    )

    assert result["paragraph"].lang == "en"
    assert len(result["selection"].selections) == 1
    assert result["selection"].selections[0].chosen == (
        "Apple is a technology company."
    )
    assert result["corrected_text"] == "Apple is a technology company."


def test_process_paragraph_empty_input():
    pipeline = make_pipeline()

    result = pipeline.process_paragraph("   ")

    assert result["corrected_text"] == "   "
    assert result["selection"].selections == []
    assert result["run_result"] is None


def test_process_paragraph_preserves_whitespace():
    pipeline = make_pipeline()

    result = pipeline.process_paragraph(
        "Apple is a company.  It makes phones."
    )

    assert result["corrected_text"].count("  ") == 1
    assert len(result["selection"].selections) == 2


def test_process_paragraph_rejects_non_string():
    pipeline = make_pipeline()

    with pytest.raises(TypeError):
        pipeline.process_paragraph(123)


def test_process_paragraph_filters_number_changes():
    pipeline = make_pipeline()

    result = pipeline.process_paragraph(
        "The price is 100 dollars."
    )

    selected = result["selection"].selections[0]

    assert selected.chosen == "The price is 100 dollars."
    assert result["run_result"].filtered_counts[0] == 2