from collections.abc import Sequence

import torch
import torch.nn.functional as F


class EmbeddingModel:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
    ):
        self.model_name = model_name
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = None

    def load_model(self):
        if self.model is not None:
            return

        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            self.model_name,
            device=str(self.device),
        )

    def encode(self, texts: str | Sequence[str]) -> torch.Tensor:
        if isinstance(texts, str):
            texts = [texts]
        elif not isinstance(texts, Sequence):
            raise TypeError("texts must be a string or a sequence of strings")

        if not all(isinstance(text, str) for text in texts):
            raise TypeError("All items in texts must be strings")

        if not texts:
            return torch.empty((0, 0), device=self.device)

        self.load_model()

        return self.model.encode(
            list(texts),
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def similarity(self, text_a: str, text_b: str) -> float:
        if not isinstance(text_a, str) or not isinstance(text_b, str):
            raise TypeError("Both inputs must be strings")

        embeddings = self.encode([text_a, text_b])

        return F.cosine_similarity(
            embeddings[0].unsqueeze(0),
            embeddings[1].unsqueeze(0),
            dim=1,
        ).item()

    def similarities(
        self,
        source: str,
        candidates: Sequence[str],
    ) -> list[float]:
        if not isinstance(source, str):
            raise TypeError("source must be a string")
        if not isinstance(candidates, Sequence):
            raise TypeError("candidates must be a sequence of strings")
        if not all(isinstance(text, str) for text in candidates):
            raise TypeError("All candidates must be strings")
        if not candidates:
            return []

        embeddings = self.encode([source, *candidates])

        scores = F.cosine_similarity(
            embeddings[0].unsqueeze(0),
            embeddings[1:],
            dim=1,
        )

        return scores.tolist()