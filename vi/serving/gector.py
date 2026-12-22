"""Frozen GECToR inference kept only for the existing Vietnamese API.

The active research pipeline lives in vi.spelling_e2e. This module contains no
training, calibration, candidate export or dataset preparation entry point.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from common.manifest import file_sha256

IGNORE = -100

KEEP = "KEEP"


DELETE = "DELETE"


REPLACE_PREFIX = "REPLACE_"


APPEND_PREFIX = "APPEND_"


MAX_ROUNDS = 5


def apply_labels(tokens: list[str], labels: list[str]) -> list[str]:
    """Áp một vòng nhãn: trả về chuỗi token sau khi sửa."""
    if len(tokens) != len(labels):
        raise ValueError(f"lệch độ dài: {len(tokens)} token vs {len(labels)} nhãn")
    out: list[str] = []
    for token, label in zip(tokens, labels):
        if label == DELETE:
            continue
        if label == KEEP:
            out.append(token)
        elif label.startswith(REPLACE_PREFIX):
            out.append(label[len(REPLACE_PREFIX):])
        elif label.startswith(APPEND_PREFIX):
            out.append(token)
            out.append(label[len(APPEND_PREFIX):])
        else:
            raise ValueError(f"nhãn lạ: {label!r}")
    return out

class GectorCollator:
    """Đóng gói mẫu tag: encode từng âm tiết, giữ chỉ số subword đầu, cắt ở biên token.

    Mỗi mẫu có thể có ``labels`` (train/dev loss) hoặc ``None`` (suy luận). Vị trí
    ngoài vocab đích nhận label ``IGNORE`` nhưng detect gold vẫn là 1 (mục 4 hợp đồng).
    """

    def __init__(self, tokenizer, label_to_id: dict[str, int], max_len: int = 128):
        self.tokenizer = tokenizer
        self.label_to_id = label_to_id
        self.max_len = max_len
        self.cls_id = tokenizer.bos_token_id
        self.sep_id = tokenizer.eos_token_id
        self.pad_id = tokenizer.pad_token_id
        self._cache: dict[str, list[int]] = {}

    def _encode_token(self, token: str) -> list[int]:
        ids = self._cache.get(token)
        if ids is None:
            ids = self.tokenizer.encode(token, add_special_tokens=False)
            self._cache[token] = ids
        return ids

    def encode_sample(self, tokens: list[str], labels: list[str] | None) -> dict:
        budget = self.max_len - 2  # dành chỗ cho <s> và </s>
        input_ids = [self.cls_id]
        first_idx: list[int] = []
        tag_ids: list[int] = []
        detect_ids: list[int] = []
        running = 0
        truncated = False
        for token in tokens:
            sub = self._encode_token(token)
            if running + len(sub) > budget:
                if running == 0:
                    # token đơn lẻ dài hơn cả budget (không có trong dữ liệu thật, max 21):
                    # cắt lấy phần đầu để encoder vẫn có trạng thái, đếm là bị cắt
                    sub = sub[:budget]
                    truncated = True
                else:
                    truncated = True  # cắt ở biên token: bỏ nguyên token này và phần đuôi
                    break
            first_idx.append(1 + running)
            running += len(sub)
            input_ids.extend(sub)
        input_ids.append(self.sep_id)
        if labels is None:
            tag_ids = [IGNORE] * len(first_idx)
            detect_ids = [IGNORE] * len(first_idx)
        else:
            if len(labels) != len(tokens):
                raise ValueError(f"labels ({len(labels)}) và tokens ({len(tokens)}) lệch độ dài")
            for i in range(len(first_idx)):
                label = labels[i]
                if label == KEEP:
                    tag_ids.append(self.label_to_id[KEEP])
                    detect_ids.append(0)
                    continue
                detect_ids.append(1)  # nhãn detect = 1 khi gold tag khác KEEP (mục 4)
                tag_ids.append(self.label_to_id.get(label, IGNORE))  # ngoài vocab: bỏ khỏi loss tag
        return {
            "input_ids": input_ids,
            "first_idx": first_idx,
            "tag_ids": tag_ids,
            "detect_ids": detect_ids,
            "truncated": truncated,
        }

    def __call__(self, batch: list[dict]) -> dict:
        encoded = [self.encode_sample(rec["tokens"], rec.get("labels")) for rec in batch]
        seq_len = max(len(e["input_ids"]) for e in encoded)
        n_tokens = max(len(e["first_idx"]) for e in encoded)
        input_ids = torch.full((len(encoded), seq_len), self.pad_id, dtype=torch.long)
        attention = torch.zeros((len(encoded), seq_len), dtype=torch.long)
        first_idx = torch.zeros((len(encoded), n_tokens), dtype=torch.long)
        tag_ids = torch.full((len(encoded), n_tokens), IGNORE, dtype=torch.long)
        detect_ids = torch.full((len(encoded), n_tokens), IGNORE, dtype=torch.long)
        for i, e in enumerate(encoded):
            L = len(e["input_ids"])
            input_ids[i, :L] = torch.tensor(e["input_ids"])
            attention[i, :L] = 1
            T = len(e["first_idx"])
            first_idx[i, :T] = torch.tensor(e["first_idx"])
            tag_ids[i, :T] = torch.tensor(e["tag_ids"])
            detect_ids[i, :T] = torch.tensor(e["detect_ids"])
        return {
            "input_ids": input_ids,
            "attention_mask": attention,
            "first_idx": first_idx,
            "tag_ids": tag_ids,
            "detect_ids": detect_ids,
            "n_included": [len(e["first_idx"]) for e in encoded],
            "n_truncated": sum(1 for e in encoded if e["truncated"]),
            "sample_ids": [rec.get("sample_id", "") for rec in batch],
            "sources": [rec.get("source", "") for rec in batch],
        }


class GectorTwoHead(nn.Module):
    """PhoBERT + 2 đầu như GECToR gốc (mục 4): detect nhị phân và labeling, đọc hidden tại subword đầu."""

    def __init__(self, encoder, n_labels: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.detect = nn.Linear(hidden, 2)
        self.labeling = nn.Linear(hidden, n_labels)

    def token_states(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, first_idx: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        idx = first_idx.unsqueeze(-1).expand(-1, -1, hidden.size(-1))
        return self.dropout(hidden.gather(1, idx))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, first_idx: torch.Tensor):
        states = self.token_states(input_ids, attention_mask, first_idx)
        return self.detect(states), self.labeling(states)


def load_checkpoint(path: Path, encoder_factory=None, dropout: float = 0.1) -> tuple[GectorTwoHead, list[str], dict]:
    # meta của checkpoint sinh trước 2026-12-02 có thể còn object TorchVersion trong
    # trường "torch" — lớp này chỉ bọc chuỗi phiên bản, vô hại, nên allowlist để nạp được
    from torch.torch_version import TorchVersion

    with torch.serialization.safe_globals([TorchVersion]):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    labels = payload["labels"]
    meta = payload["meta"]
    if encoder_factory is not None:
        encoder = encoder_factory(meta["model"], meta.get("revision"))
    elif "encoder_config" in payload:
        config = payload["encoder_config"].copy()
        encoder = AutoModel.from_config(AutoConfig.for_model(config.pop("model_type"), **config))
    else:
        encoder = AutoModel.from_pretrained(meta["model"], revision=meta.get("revision"))
    model = GectorTwoHead(encoder, len(labels), dropout=meta.get("dropout", dropout))
    model.load_state_dict(payload["model_state"])
    return model, labels, payload

@dataclass(frozen=True)
class Thresholds:
    mode: str
    detect: float
    tag: float
    mask_zero_samples: bool = False


@dataclass(frozen=True)
class TokenScores:
    detect: float
    keep: float
    options: tuple[tuple[str, float], ...]


class BatchedTagger:
    def __init__(
        self, model, collator, labels: list[str], device: torch.device, batch_size: int,
        observed_tags: set[str] | None = None,
    ):
        if len(labels) < 2 or labels[0] != KEEP:
            raise ValueError("Checkpoint needs KEEP at id 0 and at least one edit tag")
        self.model = model.to(device).eval()
        self.collator = collator
        self.labels = labels
        self.device = device
        self.batch_size = batch_size
        self.scores: dict[tuple[str, ...], list[TokenScores]] = {}
        self.masked_scores: dict[tuple[str, ...], list[TokenScores]] = {}
        self.views = [(self.scores, torch.arange(len(labels), device=device))]
        if observed_tags is not None:
            observed_ids = [i for i, label in enumerate(labels) if label == KEEP or label in observed_tags]
            if len(observed_ids) < 2:
                raise ValueError("Mask needs at least one observed edit tag")
            self.views.append((self.masked_scores, torch.tensor(observed_ids, device=device)))

    @torch.inference_mode()
    def prime(self, sentences: list[tuple[str, ...]]) -> None:
        pending = sorted(set(sentences) - self.scores.keys(), key=lambda tokens: (len(tokens), tokens))
        for start in range(0, len(pending), self.batch_size):
            group = pending[start : start + self.batch_size]
            batch = self.collator([{"tokens": list(tokens)} for tokens in group])
            detect, tags = self.model(
                *(batch[name].to(self.device) for name in ("input_ids", "attention_mask", "first_idx")),
            )
            detect = detect.softmax(-1)[..., 1].cpu().tolist()
            for bank, label_ids in self.views:
                view = tags if bank is self.scores else tags.index_select(-1, label_ids)
                tag_logp = view.log_softmax(-1)
                keep = tag_logp[..., 0].exp().cpu().tolist()
                options, ids = tag_logp[..., 1:].topk(min(5, len(label_ids) - 1), dim=-1)
                options, ids = options.exp().cpu().tolist(), label_ids[ids + 1].cpu().tolist()
                for i, tokens in enumerate(group):
                    bank[tokens] = [
                        TokenScores(detect[i][j], keep[i][j], tuple(
                            (self.labels[k], p) for k, p in zip(ids[i][j], options[i][j], strict=True)
                        ))
                        for j in range(batch["n_included"][i])
                    ]

    def decode(self, sentences: list[tuple[str, ...]], thresholds: Thresholds, rounds: int) -> list[tuple[str, ...]]:
        states = list(sentences)
        seen = [{sentence} for sentence in states]
        active = list(range(len(states)))
        bank = self.masked_scores if thresholds.mask_zero_samples else self.scores
        for _ in range(rounds):
            if not active:
                break
            self.prime([states[i] for i in active])
            next_active = []
            for i in active:
                state = states[i]
                labels = [KEEP] * len(state)
                for pos, token in enumerate(bank[state]):
                    tag, probability = token.options[0]
                    if token.detect >= thresholds.detect and probability >= thresholds.tag:
                        if thresholds.mode == "non_keep" or probability > token.keep:
                            labels[pos] = tag
                if all(label == KEEP for label in labels):
                    continue
                candidate = tuple(apply_labels(list(state), labels))
                if candidate not in seen[i]:
                    states[i] = candidate
                    seen[i].add(candidate)
                    next_active.append(i)
            active = next_active
        return states


def load_tagger(checkpoint_dir: Path, device: str, batch_size: int, observed=None):
    model, labels, payload = load_checkpoint(checkpoint_dir / "model.pt")
    meta = payload["meta"]
    del payload
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
    collator = GectorCollator(tokenizer, {label: i for i, label in enumerate(labels)}, meta["max_len"])
    return BatchedTagger(model, collator, labels, torch.device(device), batch_size, observed), meta

def read_decoder(checkpoint):
    checkpoint = Path(checkpoint)
    lock = json.loads((checkpoint / "decoder.json").read_text(encoding="utf-8"))
    files = lock["checkpoint_files_sha256"]
    if set(files) != {"model.pt", "tokenizer_config.json", "vocab.txt", "bpe.codes", "added_tokens.json"}:
        raise ValueError("Expected complete checkpoint/tokenizer hashes")
    for name, expected in files.items():
        if file_sha256(checkpoint / name) != expected:
            raise ValueError(f"Checkpoint/tokenizer hash mismatch: {name}")
    if lock["thresholds"].get("mask_zero_samples"):
        raise ValueError("Masked decoding requires the original observed-tag inventory")
    if not 1 <= lock["max_rounds"] <= 5:
        raise ValueError("Expected one to five locked decoding rounds")
    return lock
