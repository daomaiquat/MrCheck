import pytest

from en.candidate_generators.t5_generator import T5Generator


def test_generator_initialization():
    generator = T5Generator()

    assert generator.model is None
    assert generator.tokenizer is None
    assert generator.device.type in {"cuda", "cpu"}


def test_empty_input():
    generator = T5Generator()

    assert generator.generate("") == []
    assert generator.generate("   ") == []


def test_reject_non_string_input():
    generator = T5Generator()

    with pytest.raises(TypeError):
        generator.generate(None)


def test_reject_invalid_num_beams():
    generator = T5Generator()

    with pytest.raises(ValueError):
        generator.generate("This is a test.", num_beams=0)


def test_reject_invalid_num_return_sequences():
    generator = T5Generator()

    with pytest.raises(ValueError):
        generator.generate(
            "This is a test.",
            num_beams=2,
            num_return_sequences=3,
        )


def test_batch_empty_inputs():
    generator = T5Generator()

    assert generator.generate_batch([]) == []
    assert generator.generate_batch(["", "  "]) == [[], []]

def test_generate_records(monkeypatch):
    generator = T5Generator()

    monkeypatch.setattr(
        generator,
        "generate",
        lambda *args, **kwargs: [
            "This is a test.",
            "This was a test.",
        ],
    )

    records = generator.generate_records(
        para_id="p001",
        sent_id=0,
        text="This are a test.",
    )

    assert len(records) == 2
    assert records[0].para_id == "p001"
    assert records[0].sent_id == 0
    assert records[0].source_text == "This are a test."
    assert records[0].candidate_text == "This is a test."
    assert records[0].gen_source == "t5"
    assert records[0].beam_rank == 0
    assert records[1].beam_rank == 1