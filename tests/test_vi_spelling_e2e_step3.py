from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vi.spelling_e2e.detector import PhoBertInput, SpanGapDetector, detect_positions, detector_loss
from vi.spelling_e2e.edit_ops import EditOp, apply_edits
from vi.spelling_e2e.local_candidates import LocalCandidates, LocalRules
from vi.spelling_e2e.measure_local import candidate_metrics, position_metrics


class Tokenizer:
    bos_token_id, pad_token_id, eos_token_id, unk_token_id = range(4)

    def get_vocab(self):
        return {"kế_hoạch": 4, "sáng": 5}

    def tokenize(self, word):
        return ["hoa@@", "c"] if word == "hoac" else [word]

    def convert_tokens_to_ids(self, pieces):
        return [self.get_vocab().get(piece, self.unk_token_id) for piece in pieces]


def test_compound_subword_and_nfd_keep_verbatim_surface_offsets():
    mapped = PhoBertInput(Tokenizer()).encode("kế hoạch sa\u0301ng hoac.")
    assert mapped.tokens == [("kế", 0, 2), ("hoạch", 3, 8), ("sa\u0301ng", 9, 14), ("hoac", 15, 19), (".", 19, 20)]
    assert mapped.pieces == [(1, 2), (1, 2), (2, 3), (3, 5), (5, 6)]
    assert mapped.within_word == [0, 1, 0, 0, 0]
    assert mapped.word_edges == {0, 2, 3, 4, 5}
    assert mapped.ids[:3] == [0, 4, 5]


def test_edge_gaps_and_encoder_limit():
    text = "  hoac. "
    mapper = PhoBertInput(Tokenizer())
    mapped = mapper.encode(text)
    opened = detect_positions(mapped, [[0.2, 0.7, 0.1], [1, 0, 0]], [0.9, 0.1, 0.9], 0.5, 0.5)
    assert [(p["start"], p["end"]) for p in opened if "p_span" in p] == [(2, 6)]
    assert [p["position"] for p in opened if "p_gap" in p] == [2, 7]
    assert detect_positions(PhoBertInput(Tokenizer(), 4).encode(text), [], [], 0.5, 0.5) == []


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embedding = nn.Embedding(8, self.config.hidden_size)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def test_bio_and_gap_loss_ignore_padding_and_backpropagate():
    mapper = PhoBertInput(Tokenizer())
    examples = []
    for text, bio, gaps in [("kế hoạch", ["B", "I"], [1, 0, 1]), ("hoac", ["O"], [0, 0])]:
        encoding = mapper.encode(text)
        examples.append((encoding, {
            "para_id": text, "tokens": encoding.tokens, "gap_offsets": encoding.gaps,
            "span_labels": bio, "gap_labels": gaps,
        }))
    batch = mapper.collate(examples, "cpu")
    model = SpanGapDetector(Encoder()).eval()
    bio, gap = model(batch)
    assert bio.shape == (2, 2, 3)
    assert gap.shape == (2, 3)
    assert not torch.equal(bio[0, 0], bio[0, 1])
    weights, gap_weight = torch.tensor([1., 2., 2.]), torch.tensor(3.)
    loss = detector_loss(bio, gap, batch, weights, gap_weight, 1.)
    changed_bio, changed_gap = bio.detach().clone(), gap.detach().clone()
    changed_bio[1, -1] = 1000
    changed_gap[1, -1] = 1000
    torch.testing.assert_close(loss, detector_loss(changed_bio, changed_gap, batch, weights, gap_weight, 1.))
    loss.backward()
    assert model.encoder.embedding.weight.grad.abs().sum() > 0
    assert model.bio.weight.grad.abs().sum() > 0
    assert model.gap.weight.grad.abs().sum() > 0


def test_rule_copy_and_gap_proposals_reconstruct_text_and_keep_evidence():
    paragraph = "Có kế hoạch.\nDựa kế hoạc."
    spans = [(0, 12), (13, len(paragraph))]
    text = paragraph[13:]
    mapped = PhoBertInput(Tokenizer()).encode(text)
    rules = LocalRules({
        "confusion_correct_to_wrong": {"hoạch": {"hoạc": 2}},
        "lexicon_target_counts": {"hoạch": 3, "vào": 4, "kế": 2, "dựa": 1},
    }, ["Dựa vào kế hoạch."])
    proposals = LocalCandidates(rules).propose(paragraph, spans, 1, mapped, [
        {"start": 7, "end": 11, "p_span": 0.9, "token_start": 2, "token_end": 3},
        {"position": 3, "p_gap": 0.9, "gap_index": 1},
    ])
    span, gap = proposals
    edit = next(item for item in span["rule_copy"] if item["replacement"] == "hoạch")
    assert set(edit["sources"]) == {"copy", "rule"}
    assert edit["evidence"][0]["sent_id"] == 0
    insertion = gap["rule"][0]
    assert apply_edits(text, [EditOp(**insertion)]) == "Dựa vào kế hoạc."
    assert span["keep"] and gap["keep"]


def test_gold_metrics_separate_exact_detection_from_conditional_candidate_recall():
    text = "dựa dựa kế."
    labeled = {
        "tokens": [("dựa", 0, 3), ("dựa", 4, 7), ("kế", 8, 10), (".", 10, 11)],
        "span_labels": ["O", "B", "O", "O"], "gap_labels": [0, 0, 1, 0, 0],
        "gap_offsets": [(0, 0), (3, 4), (7, 8), (10, 10), (11, 11)],
    }
    edits = [
        {"start": 3, "end": 7, "before": " dựa", "replacement": "", "kind": "delete"},
        {"start": 7, "end": 7, "before": "", "replacement": " vào", "kind": "insert"},
    ]
    gold = {"text": text, "edits": edits, "aligned_slots": []}
    alternative_delete = {"start": 0, "end": 4, "before": "dựa ", "replacement": ""}
    opened = [{"start": 4, "end": 7, "token_start": 1, "token_end": 2, "p_span": .9,
               "rule": [alternative_delete], "rule_copy": [], "rule_copy_mlm": []}]
    metrics = position_metrics([labeled], [opened])
    report = candidate_metrics([gold], [labeled], [opened], [1])
    assert metrics["span"]["recall"] == 1 and metrics["gap"]["recall"] == 0
    assert report["edits"]["opened_gold_edits"] == 1
    assert report["edits"]["missed_at_detector"] == 1
    assert report["edits"]["conditional"]["rule"]["1"]["recall"] == 1
