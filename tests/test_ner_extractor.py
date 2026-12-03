import pytest

from en.ner_extractor import NERExtractor


class FakeEntity:
    def __init__(self, text, label, start, end):
        self.text = text
        self.label_ = label
        self.start_char = start
        self.end_char = end


class FakeDoc:
    def __init__(self, entities):
        self.ents = entities


class FakeNLP:
    def __call__(self, text):
        if "Apple" in text:
            return FakeDoc([
                FakeEntity("Apple", "ORG", 0, 5),
                FakeEntity("New York", "GPE", 19, 27),
            ])
        return FakeDoc([])

    def pipe(self, texts):
        return [self(text) for text in texts]


def test_init_and_lazy_loading():
    extractor = NERExtractor()

    assert extractor.model_name == "en_core_web_sm"
    assert extractor.nlp is None


def test_empty_input():
    extractor = NERExtractor()

    assert extractor.extract("") == []
    assert extractor.extract("   ") == []
    assert extractor.nlp is None


def test_reject_non_string():
    extractor = NERExtractor()

    with pytest.raises(TypeError):
        extractor.extract(123)


def test_extract_entities(monkeypatch):
    extractor = NERExtractor()
    monkeypatch.setattr(
        extractor,
        "load_model",
        lambda: setattr(extractor, "nlp", FakeNLP()),
    )

    result = extractor.extract("Apple is based in New York.")

    assert result == [
        {
            "text": "Apple",
            "label": "ORG",
            "start": 0,
            "end": 5,
        },
        {
            "text": "New York",
            "label": "GPE",
            "start": 19,
            "end": 27,
        },
    ]


def test_extract_batch(monkeypatch):
    extractor = NERExtractor()
    monkeypatch.setattr(
        extractor,
        "load_model",
        lambda: setattr(extractor, "nlp", FakeNLP()),
    )

    results = extractor.extract_batch([
        "Apple is based in New York.",
        "This is a simple sentence.",
    ])

    assert len(results) == 2
    assert results[0][0]["text"] == "Apple"
    assert results[1] == []


def test_extract_batch_empty():
    extractor = NERExtractor()

    assert extractor.extract_batch([]) == []
    assert extractor.nlp is None


def test_extract_batch_rejects_invalid_input():
    extractor = NERExtractor()

    with pytest.raises(TypeError):
        extractor.extract_batch("Hello")

    with pytest.raises(TypeError):
        extractor.extract_batch(["Hello", 123])