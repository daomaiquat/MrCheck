"""Generate local edits from text, detector positions, and train-only resources."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from itertools import zip_longest
from pathlib import Path
from unicodedata import normalize

import torch
from transformers import AutoModelForMaskedLM

from vi.candidate_generators.spelling_rules import BigramContinuation, RuleCandidates
from vi.spelling_e2e.detector import PHOBERT, REVISION, Encoding
from vi.spelling_e2e.edit_ops import EditGroup, EditOp, copy_candidates
from vi.spelling_e2e.pool import merge_groups
from vi.spelling_e2e.prepare_data import read_jsonl


def rank_edits(sources: list[list[EditOp]], k: int) -> list[dict]:
    lists = [list({edit.key: edit for edit in source}.values()) for source in sources]
    interleaved = [
        edit for batch in zip_longest(*lists) for edit in batch if edit is not None
    ]
    keys = list(dict.fromkeys(edit.key for edit in interleaved))[:k]
    retained = set(keys)
    merged = {
        group.edits[0].key: group.edits[0]
        for group in merge_groups([EditGroup((edit,)) for edit in interleaved if edit.key in retained])
    }
    return [asdict(merged[key]) for key in keys]


class LocalRules:
    def __init__(self, resources: dict, train_targets: list[str]):
        self.rules = RuleCandidates.from_train_resources(resources)
        self.frequency = resources["lexicon_target_counts"]
        self.forward = BigramContinuation(train_targets)
        self.backward = BigramContinuation(" ".join(reversed(text.split())) for text in train_targets)
        self.start_words = Counter(text.split()[0].casefold() for text in train_targets if text.split())
        self.confusion = resources["confusion_correct_to_wrong"]

    @classmethod
    def load(cls, data: Path):
        resources = json.loads((data / "train_resources.json").read_text(encoding="utf-8"))
        return cls(resources, [row["target"] for row in read_jsonl(data / "train.gold.jsonl")])

    def span(self, text: str, sent_id: int, start: int, end: int) -> list[EditOp]:
        before = text[start:end]
        nfc = normalize("NFC", before)
        words = nfc.split()
        proposed = []
        if len(words) == 1:
            by_rule = self.rules.for_token(nfc)
            counts = self.confusion
            ranked = sorted(
                {word for variants in by_rule.values() for word in variants},
                key=lambda word: (
                    -counts.get(word.casefold(), {}).get(nfc.casefold(), 0),
                    -self.frequency.get(word.casefold(), 0), word,
                ),
            )
            proposed.extend(ranked)
            proposed[:0] = [
                f"{nfc[:i]} {nfc[i:]}" for i in range(1, len(nfc))
                if nfc[:i].casefold() in self.frequency and nfc[i:].casefold() in self.frequency
            ]
        elif "".join(words).casefold() in self.frequency:
            proposed.append("".join(words))
        ranked_edits = [
            EditOp(sent_id, start, end, before, replacement, ("rule",))
            for replacement in proposed if replacement != before
        ]
        if any(ch.isalpha() for ch in before):
            lo, hi = start, end
            if lo and text[lo - 1] == " ":
                lo -= 1
            elif hi < len(text) and text[hi] == " ":
                hi += 1
            ranked_edits.insert(min(2, len(ranked_edits)), EditOp(sent_id, lo, hi, text[lo:hi], "", ("rule",)))
        return ranked_edits

    def gap(self, text: str, sent_id: int, encoding: Encoding, position: dict) -> list[EditOp]:
        i = position["gap_index"]
        tokens = encoding.tokens
        left = normalize("NFC", tokens[i - 1][0]).casefold() if i else ""
        right = normalize("NFC", tokens[i][0]).casefold() if i < len(tokens) else ""
        forward = self.forward.counts.get(left, {}) if i else self.start_words
        backward = self.backward.counts.get(right, {})
        words = sorted(
            (set(forward) | set(backward)) & self.rules.legal - {left, right},
            key=lambda word: (
                -(word in forward and word in backward),
                -(forward.get(word, 0) + backward.get(word, 0)), word,
            ),
        )
        offset = position["position"]
        prefix = " " if offset and not text[offset - 1].isspace() and text[offset - 1] not in "([{\"“" else ""
        suffix = " " if offset < len(text) and (text[offset].isalnum() or text[offset] in "([{\"“") else ""
        return [
            EditOp(sent_id, offset, offset, "", prefix + (word if i else word.capitalize()) + suffix, ("ngram",))
            for word in words
        ]


SNAPSHOT = "checkpoints/vi/phobert-base"


def verify_snapshot(directory) -> str:
    """Return the directory path when its pinned manifest matches every file."""
    from common.manifest import file_sha256
    from pathlib import Path

    path = Path(directory)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "phobert_snapshot_v1" or manifest.get("revision") != REVISION:
        raise ValueError("Unsupported PhoBERT snapshot manifest")
    for name, checksum in manifest["files"].items():
        if file_sha256(path / name) != checksum:
            raise ValueError(f"PhoBERT snapshot drift: {name}")
    return str(path)


class MaskedFills:
    def __init__(self, tokenizer, device, *, local_files_only=False, model_path=None):
        self.tokenizer = tokenizer
        self.device = device
        if model_path is None and Path(SNAPSHOT, "manifest.json").is_file():
            model_path = verify_snapshot(SNAPSHOT)
        if model_path:
            self.model = AutoModelForMaskedLM.from_pretrained(model_path, local_files_only=True)
        else:
            self.model = AutoModelForMaskedLM.from_pretrained(
                PHOBERT, revision=REVISION, local_files_only=local_files_only,
            )
        self.model = self.model.to(device).eval()
        self.source = model_path or f"{PHOBERT}@{REVISION}"

    @torch.inference_mode()
    def spans(self, text: str, sent_id: int, encoding: Encoding, positions: list[dict], k: int) -> dict:
        jobs = []
        for index, position in enumerate(positions):
            if "p_span" not in position:
                continue
            i, j = position["token_start"], position["token_end"]
            if i in encoding.word_edges and j in encoding.word_edges:
                left, right = encoding.pieces[i][0], encoding.pieces[j - 1][1]
                ids = encoding.ids[:left] + [self.tokenizer.mask_token_id] + encoding.ids[right:]
                jobs.append((index, left, ids))
        out = {}
        for offset in range(0, len(jobs), 16):
            batch = jobs[offset:offset + 16]
            length = max(len(ids) for _, _, ids in batch)
            input_ids = torch.full((len(batch), length), self.tokenizer.pad_token_id, device=self.device)
            attention = torch.zeros_like(input_ids)
            for row, (_, _, ids) in enumerate(batch):
                input_ids[row, :len(ids)] = torch.tensor(ids, device=self.device)
                attention[row, :len(ids)] = 1
            logits = self.model(input_ids=input_ids, attention_mask=attention).logits
            for row, (index, mask, _) in enumerate(batch):
                position = positions[index]
                start, end = position["start"], position["end"]
                before = text[start:end]
                pool = logits[row, mask].topk(min(k * 8, logits.size(-1))).indices.tolist()
                edits = []
                for piece in self.tokenizer.convert_ids_to_tokens(pool):
                    if not all(word.isalpha() for word in piece.split("_")):
                        continue
                    replacement = RuleCandidates._form("", piece.replace("_", " "), before, "")
                    if replacement != before:
                        edits.append(EditOp(sent_id, start, end, before, replacement, ("mlm",)))
                out[index] = edits[:k]
        return out


class LocalCandidates:
    def __init__(self, rules: LocalRules, fills: MaskedFills | None = None, k=8):
        self.rules = rules
        self.fills = fills
        self.k = k

    def propose(self, paragraph: str, spans: list, sent_id: int, encoding: Encoding, positions: list[dict]) -> list[dict]:
        start, end = spans[sent_id]
        text = paragraph[start:end]
        mlm = self.fills.spans(text, sent_id, encoding, positions, self.k) if self.fills else {}
        result = []
        for i, position in enumerate(positions):
            copied = []
            if "p_span" in position:
                start, end = position["start"], position["end"]
                rules = self.rules.span(text, sent_id, start, end)
                flags = [(a, b) for _, a, b in encoding.tokens[position["token_start"]:position["token_end"]]]
                copied = [edit for group in copy_candidates(paragraph, spans, sent_id, flags) for edit in group.edits]
            else:
                rules = self.rules.gap(text, sent_id, encoding, position)
            result.append({
                **position, "keep": True,
                "rule": rank_edits([rules], self.k),
                "rule_copy": rank_edits([rules, copied], self.k),
                "rule_copy_mlm": rank_edits([rules, copied, mlm.get(i, [])], self.k),
            })
        return result
