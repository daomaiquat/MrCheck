"""Mean-pooled SBERT and subword FastText embeddings for Week-1 diagnostics."""
import re


class VietnameseSBERT:
    def __init__(self, model_path="keepitreal/vietnamese-sbert", *, revision=None,
                 device="cpu", local_files_only=False):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_path, revision=revision, device=device,
                                         local_files_only=local_files_only)
        self.model.max_seq_length = 256
        self.truncated = self.total = 0

    def encode(self, texts):
        lengths = self.model.tokenizer(texts, truncation=False)["input_ids"]
        self.truncated += sum(len(ids) > 256 for ids in lengths)
        self.total += len(texts)
        return self.model.encode(texts, batch_size=16, normalize_embeddings=True,
                                 show_progress_bar=False)

    def diagnostics(self):
        return {"max_seq_length": 256, "inputs": self.total, "truncated": self.truncated,
                "truncation_rate": self.truncated / self.total if self.total else 0.0}


class FastTextEmbedding:
    def __init__(self, model_path):
        from vi.evaluation.fasttext_mmap import FastTextMmap
        self.model = FastTextMmap(model_path)
        if self.model.get_dimension() != 300:
            raise ValueError("Expected cc.vi.300 binary model")

    def encode(self, texts):
        import numpy as np
        vectors = []
        for text in texts:
            # A declared syllable-tokenization baseline, keeping OOV subword vectors.
            tokens = re.findall(r"\w+", text.lower(), flags=re.UNICODE)
            if not tokens:
                raise ValueError("Cannot embed empty text")
            vector = np.mean([self.model.get_word_vector(t) for t in tokens], axis=0)
            norm = np.linalg.norm(vector)
            if not norm:
                raise ValueError("Zero FastText vector")
            vectors.append(vector / norm)
        return np.asarray(vectors)

    def diagnostics(self):
        return {"dimension": 300, "tokenization": "lowercase_unicode_syllables",
                "oov": "binary_subword_vectors", "reader": "mmap_dense_unpruned_v12"}
