"""PhoBERT BIO and gap heads on verbatim surface offsets."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from unicodedata import normalize

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from vi.data.tokenization import tokenize_with_offsets

PHOBERT = "vinai/phobert-base"
REVISION = "01daacda68afe13d83023d16ec647239e344a1e6"
BIO = {"O": 0, "B": 1, "I": 2}
MAX_COMPOUND = 5
IGNORE = -100


@dataclass
class Encoding:
    tokens: list[tuple[str, int, int]]
    ids: list[int]
    pieces: list[tuple[int, int]]
    within_word: list[int]
    word_edges: set[int]
    gaps: list[tuple[int, int]]
    over_limit: bool


class PhoBertInput:
    """Segment using the pinned PhoBERT compound vocabulary and preserve source boundaries."""

    def __init__(self, tokenizer, max_length: int = 128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.compounds = {
            word.casefold() for word in tokenizer.get_vocab()
            if "_" in word and all(part.isalpha() for part in word.split("_"))
        }
        self._pieces = lru_cache(maxsize=32768)(self._word_pieces)

    def _word_pieces(self, word: str) -> tuple[list[int], list[tuple[int, int]]]:
        pieces = self.tokenizer.tokenize(word)
        ids = self.tokenizer.convert_tokens_to_ids(pieces) or [self.tokenizer.unk_token_id]
        surfaces = [piece.removesuffix("@@") for piece in pieces]
        if "".join(surfaces) != word:
            return ids, [(0, len(word))] * len(ids)
        edges = [0]
        for part in surfaces:
            edges.append(edges[-1] + len(part))
        return ids, list(zip(edges, edges[1:]))

    def encode(self, text: str) -> Encoding:
        tokens = tokenize_with_offsets(text, "split")
        words = [normalize("NFC", token) for token, _, _ in tokens]
        ids = [self.tokenizer.bos_token_id]
        pieces, within_word, word_edges = [], [], {0}
        i = 0
        while i < len(words):
            stop = min(i + MAX_COMPOUND, len(words))
            while stop > i + 1 and "_".join(words[i:stop]).casefold() not in self.compounds:
                stop -= 1
            parts = words[i:stop]
            word_ids, offsets = self._pieces("_".join(parts))
            left = 0
            for j, part in enumerate(parts):
                right = left + len(part)
                touched = [k for k, (a, b) in enumerate(offsets) if a < right and left < b]
                piece_start = len(ids) + (touched[0] if touched else 0)
                piece_end = len(ids) + (touched[-1] + 1 if touched else len(word_ids))
                pieces.append((piece_start, piece_end))
                within_word.append(j)
                left = right + 1
            ids.extend(word_ids)
            word_edges.add(stop)
            i = stop
        ids.append(self.tokenizer.eos_token_id)
        gaps = [
            (tokens[i - 1][2] if i else 0, tokens[i][1] if i < len(tokens) else len(text))
            for i in range(len(tokens) + 1)
        ]
        return Encoding(tokens, ids, pieces, within_word, word_edges, gaps, len(ids) > self.max_length)

    def collate(self, examples: list[tuple[Encoding, dict]], device) -> dict:
        encodings, rows = zip(*examples, strict=True)
        if any(example.over_limit for example in encodings):
            raise ValueError("Do not batch sentences beyond the encoder limit")
        count = len(rows)
        width = max(len(example.tokens) for example in encodings)
        length = max(len(example.ids) for example in encodings)
        batch = {
            "input_ids": torch.full((count, length), self.tokenizer.pad_token_id, dtype=torch.long),
            "attention_mask": torch.zeros((count, length), dtype=torch.long),
            "piece_starts": torch.zeros((count, width), dtype=torch.long),
            "piece_ends": torch.zeros((count, width), dtype=torch.long),
            "within_word": torch.zeros((count, width), dtype=torch.long),
            "token_counts": torch.tensor([len(example.tokens) for example in encodings]),
            "bio": torch.full((count, width), IGNORE, dtype=torch.long),
            "gaps": torch.full((count, width + 1), IGNORE, dtype=torch.float),
        }
        for i, (encoding, row) in enumerate(examples):
            n, m = len(encoding.tokens), len(encoding.ids)
            batch["input_ids"][i, :m] = torch.tensor(encoding.ids)
            batch["attention_mask"][i, :m] = 1
            if n:
                starts, ends = zip(*encoding.pieces)
                batch["piece_starts"][i, :n] = torch.tensor(starts)
                batch["piece_ends"][i, :n] = torch.tensor(ends)
                batch["within_word"][i, :n] = torch.tensor(encoding.within_word)
            if "span_labels" in row:
                if encoding.tokens != [tuple(token) for token in row["tokens"]] or (
                    encoding.gaps != [tuple(gap) for gap in row["gap_offsets"]]
                ):
                    raise ValueError(f"Detector offsets differ from Step 2 for {row['para_id']}")
                batch["bio"][i, :n] = torch.tensor([BIO[label] for label in row["span_labels"]])
                batch["gaps"][i, :n + 1] = torch.tensor(row["gap_labels"])
        return {name: tensor.to(device) for name, tensor in batch.items()}


class SpanGapDetector(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        width = encoder.config.hidden_size
        self.position = nn.Embedding(MAX_COMPOUND, 16)
        self.bio = nn.Linear(width + 16, 3)
        self.gap = nn.Linear(2 * (width + 16), 1)
        self.dropout = nn.Dropout(0.1)

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        mask = batch["attention_mask"]
        states = self.encoder(input_ids=batch["input_ids"], attention_mask=mask).last_hidden_state
        row = torch.arange(states.size(0), device=states.device)
        prefix = F.pad(states.float().cumsum(dim=1), (0, 0, 1, 0))
        starts, ends = batch["piece_starts"], batch["piece_ends"]
        mean = (prefix[row[:, None], ends] - prefix[row[:, None], starts]) / (ends - starts).clamp_min(1)[..., None]
        token = torch.cat((mean, self.position(batch["within_word"])), dim=-1)
        zeros = token.new_zeros((len(row), 16))
        bos = torch.cat((states[:, 0].float(), zeros), dim=-1)[:, None]
        eos = torch.cat((states[row, mask.sum(dim=1) - 1].float(), zeros), dim=-1)[:, None]
        left = torch.cat((bos, token), dim=1)
        right = torch.cat((token, eos), dim=1)
        last = torch.arange(left.size(1), device=states.device) == batch["token_counts"][:, None]
        right = torch.where(last[..., None], eos, right)
        return self.bio(self.dropout(token)), self.gap(self.dropout(torch.cat((left, right), dim=-1))).squeeze(-1)

    def save(self, path: Path, tokenizer) -> None:
        self.encoder.save_pretrained(path)
        tokenizer.save_pretrained(path)
        from safetensors.torch import save_file
        save_file({key: value.cpu() for key, value in self.state_dict().items() if not key.startswith("encoder.")},
                  path / "detector_heads.safetensors")

    @classmethod
    def load(cls, path: Path, device):
        from safetensors.torch import load_file
        model = cls(AutoModel.from_pretrained(path, local_files_only=True))
        heads = load_file(path / "detector_heads.safetensors")
        result = model.load_state_dict(heads, strict=False)
        if result.unexpected_keys or any(not k.startswith("encoder.") for k in result.missing_keys):
            raise ValueError("Invalid BIO/gap head checkpoint")
        return model.to(device).eval(), AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=False)


def detector_loss(bio, gap, batch, bio_weight, gap_weight, gap_scale):
    span_target, gap_target = batch["bio"], batch["gaps"]
    span_mask, gap_mask = span_target != IGNORE, gap_target != IGNORE
    span_loss = F.cross_entropy(bio[span_mask], span_target[span_mask], weight=bio_weight, reduction="sum")
    span_loss = span_loss / bio_weight[span_target[span_mask]].sum().clamp_min(1)
    gap_loss = F.binary_cross_entropy_with_logits(gap[gap_mask], gap_target[gap_mask],
                                                  pos_weight=gap_weight, reduction="sum")
    gap_loss = gap_loss / (1 + (gap_weight - 1) * gap_target[gap_mask]).sum().clamp_min(1)
    return span_loss + gap_scale * gap_loss


def bio_spans(labels: list[int]) -> list[tuple[int, int]]:
    spans = []
    for i, label in enumerate(labels):
        if label == BIO["B"] or (label == BIO["I"] and (not spans or spans[-1][1] != i)):
            spans.append((i, i + 1))
        elif label == BIO["I"]:
            spans[-1] = (spans[-1][0], i + 1)
    return spans


def detect_positions(encoding: Encoding, bio_probs, gap_probs, span_threshold, gap_threshold) -> list[dict]:
    if encoding.over_limit:
        return []
    token_probs = [1 - probs[0] for probs in bio_probs]
    labels = [
        (BIO["I"] if probs[2] > probs[1] else BIO["B"]) if p >= span_threshold else BIO["O"]
        for p, probs in zip(token_probs, bio_probs, strict=True)
    ]
    positions = [
        {"start": encoding.tokens[i][1], "end": encoding.tokens[j - 1][2],
         "p_span": min(token_probs[i:j]), "token_start": i, "token_end": j}
        for i, j in bio_spans(labels)
    ]
    for i, probability in enumerate(gap_probs):
        if probability >= gap_threshold:
            left, right = encoding.gaps[i]
            position = right if not i else left
            positions.append({"position": position, "p_gap": probability, "gap_index": i})
    return positions


@torch.inference_mode()
def predict_batches(model, mapper: PhoBertInput, examples, batch_size: int, device):
    model.eval()
    scores = [(ex, [], []) for ex, _ in examples]
    indices = [i for i, (ex, _) in enumerate(examples) if not ex.over_limit]
    for offset in range(0, len(indices), batch_size):
        group = indices[offset:offset + batch_size]
        # Prediction does not collate labels.
        batch = mapper.collate([(examples[i][0], {}) for i in group], device)
        bio, gaps = model(batch)
        for row, i in enumerate(group):
            ex = examples[i][0]
            n = len(ex.tokens)
            scores[i] = (ex, bio[row, :n].float().softmax(-1).tolist(), gaps[row, :n + 1].float().sigmoid().tolist())
    return scores
