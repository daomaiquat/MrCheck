import pytest
import torch

from en.embedding_model import EmbeddingModel


def test_init_and_lazy_loading():
    model = EmbeddingModel(device="cpu")

    assert model.device == torch.device("cpu")
    assert model.model is None


def test_encode_empty_list():
    model = EmbeddingModel(device="cpu")

    result = model.encode([])

    assert result.shape == (0, 0)
    assert model.model is None


def test_encode_loads_model(monkeypatch):
    model = EmbeddingModel(device="cpu")

    class FakeModel:
        def encode(self, texts, **kwargs):
            assert texts == ["Hello world."]
            assert kwargs["normalize_embeddings"] is True
            return torch.tensor([[1.0, 0.0]])

    monkeypatch.setattr(model, "load_model", lambda: setattr(model, "model", FakeModel()))

    result = model.encode("Hello world.")

    assert result.shape == (1, 2)
    assert model.model is not None


def test_encode_rejects_invalid_input():
    model = EmbeddingModel(device="cpu")

    with pytest.raises(TypeError):
        model.encode(123)


def test_encode_rejects_non_string_items():
    model = EmbeddingModel(device="cpu")

    with pytest.raises(TypeError):
        model.encode(["Hello", 123])


def test_similarity(monkeypatch):
    model = EmbeddingModel(device="cpu")

    embeddings = torch.tensor([
        [1.0, 0.0],
        [1.0, 0.0],
    ])

    monkeypatch.setattr(model, "encode", lambda texts: embeddings)

    score = model.similarity("Hello", "Hello")

    assert score == pytest.approx(1.0)


def test_similarities(monkeypatch):
    model = EmbeddingModel(device="cpu")

    embeddings = torch.tensor([
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
    ])

    monkeypatch.setattr(model, "encode", lambda texts: embeddings)

    scores = model.similarities(
        "This is a sentence.",
        ["This is a sentence.", "Another sentence."],
    )

    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(0.0)


def test_similarities_empty_candidates():
    model = EmbeddingModel(device="cpu")

    assert model.similarities("Hello", []) == []
    assert model.model is None