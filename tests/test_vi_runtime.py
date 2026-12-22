"""Retained inference, token-offset and multi-reference scoring regressions."""
import pytest
import torch

from vi.data.tokenization import tokenize, tokenize_with_offsets
from vi.serving.gector import BatchedTagger, GectorCollator, IGNORE, Thresholds
from vi.evaluation.slot_metrics import VsecScorer, score_vsec_edits, vsec_slots

SMALL_VOCAB = {
    "KEEP": 0,
    "DELETE": 1,
    "REPLACE_trường": 2,
    "REPLACE_học": 3,
    "APPEND_nói": 4,
}


class StubTokenizer:
    """Mỗi ký tự là một subword — đủ để kiểm căn chỉ số subword đầu và cắt biên."""

    bos_token_id = 0
    eos_token_id = 2
    pad_token_id = 1
    unk_token_id = 3

    def encode(self, token, add_special_tokens=False):
        return [100 + ord(ch) % 50 for ch in token]


def _batch(tokens_lists, labels_lists=None, max_len=128):
    collator = GectorCollator(StubTokenizer(), SMALL_VOCAB, max_len=max_len)
    rows = []
    for i, tokens in enumerate(tokens_lists):
        row = {"tokens": tokens}
        if labels_lists is not None:
            row["labels"] = labels_lists[i]
        rows.append(row)
    return collator(rows)


def test_collator_first_subword_alignment():
    batch = _batch([["ab", "c", "d"]], [["KEEP", "REPLACE_trường", "REPLACE_ngoài_vocab"]])
    # stub: mỗi ký tự một subword → ids = [cls, a, b, c, d, sep]
    assert batch["input_ids"].tolist() == [[0, 100 + ord("a") % 50, 100 + ord("b") % 50, 100 + ord("c") % 50, 100 + ord("d") % 50, 2]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1, 1, 1]]
    assert batch["first_idx"].tolist() == [[1, 3, 4]]  # subword ĐẦU mỗi âm tiết
    assert batch["tag_ids"].tolist() == [[0, 2, IGNORE]]  # ngoài vocab → bỏ khỏi loss tag
    assert batch["detect_ids"].tolist() == [[0, 1, 1]]  # nhưng detect vẫn là lỗi
    assert batch["n_truncated"] == 0


def test_collator_pads_and_ignores_padding_positions():
    batch = _batch([["ab", "c"], ["d"]],
                   [["KEEP", "APPEND_nói"], ["KEEP"]])
    assert batch["input_ids"].shape[0] == 2
    assert batch["first_idx"].shape[1] == 2  # pad theo số token lớn nhất của batch
    # vị trí pad: first_idx = 0, label = IGNORE (không được tính vào loss)
    assert batch["first_idx"][1, 1].item() == 0
    assert batch["tag_ids"][1, 1].item() == IGNORE
    assert batch["detect_ids"][1, 1].item() == IGNORE
    # pad_id chèn vào đuôi chuỗi ngắn, attention 0
    assert batch["input_ids"][1, -1].item() == 1
    assert batch["attention_mask"][1, -1].item() == 0


def test_collator_truncates_at_token_boundary_and_counts():
    # max_len 8 → budget 6: "ab"+"c"+"d" tốn 4 subword, "efgh" (4) không đủ chỗ → bỏ cả token
    batch = _batch([["ab", "c", "d", "efgh"]], [["KEEP", "KEEP", "KEEP", "DELETE"]], max_len=8)
    assert batch["n_included"] == [3]
    assert batch["n_truncated"] == 1
    assert batch["tag_ids"].shape[1] == 3  # nhãn của token bị cắt không vào loss dưới bất kỳ hình thức nào
    # token đơn lẻ dài hơn budget → clamp đầu, vẫn đếm là bị cắt
    batch = _batch([["abcdef"]], [["KEEP"]], max_len=4)
    assert batch["n_truncated"] == 1
    assert batch["n_included"] == [1]
    assert batch["input_ids"].tolist() == [[0, 100 + ord("a") % 50, 100 + ord("b") % 50, 2]]


def test_collator_labels_length_must_match_tokens():
    with pytest.raises(ValueError, match="lệch độ dài"):
        _batch([["a", "b"]], [["KEEP"]])


def test_collator_supports_prediction_without_labels():
    batch = _batch([["ab", "c"]])
    assert batch["tag_ids"].tolist() == [[IGNORE, IGNORE]]
    assert batch["detect_ids"].tolist() == [[IGNORE, IGNORE]]


def test_vsec_slot_scoring_handles_alternatives_deletion_and_extra_edit():
    record = {
        "para_id": "vsec_example",
        "text": "a a loi sau",
        "noise_slots": [
            {"pos": [0, 2], "gold": ""},
            {"pos": [4, 7], "gold": "lỗi", "gold_alts": ["lỗi", "sai"]},
        ],
    }
    source = record["text"].split()
    slots = vsec_slots(record, "keep")
    assert score_vsec_edits(source, ["a", "sai", "sau!"], slots) == (2, 1, 0)
    assert score_vsec_edits(source, source, slots) == (0, 0, 2)

def test_zero_sample_tags_are_masked_only_in_requested_decode():
    class ToyModel(torch.nn.Module):
        def forward(self, *_):
            return torch.tensor([[[0.0, 3.0]]]), torch.tensor([[[0.0, 1.0, 3.0]]])

    def collate(_):
        return {
            "input_ids": torch.zeros((1, 1), dtype=torch.long),
            "attention_mask": torch.ones((1, 1), dtype=torch.long),
            "first_idx": torch.zeros((1, 1), dtype=torch.long),
            "n_included": [1],
        }

    tagger = BatchedTagger(
        ToyModel(), collate, ["KEEP", "REPLACE_right", "REPLACE_ghost"],
        torch.device("cpu"), batch_size=1, observed_tags={"REPLACE_right"},
    )
    assert tagger.decode([("bad",)], Thresholds("non_keep", 0.5, 0.5), 1) == [("ghost",)]
    assert tagger.decode([("bad",)], Thresholds("non_keep", 0.5, 0.5, True), 1) == [("right",)]


def test_vsec_scorer_reports_seen_slot_recall_without_mixing_false_positives():
    rows = [{
        "para_id": "example", "text": "aa bb cc", "target": "a b cc",
        "noise_slots": [{"pos": [0, 2], "gold": "a"}, {"pos": [3, 5], "gold": "b", "gold_alts": ["be"]}],
    }]
    metrics = VsecScorer(rows).score([["a", "bb", "wrong"]], seen_pairs={(("aa",), ("a",))})
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (1, 1, 1)
    assert metrics["recall_by_seen_pair"]["seen"] == {"gold_slots": 1, "tp": 1, "recall": 1.0}
    assert metrics["recall_by_seen_pair"]["unseen"] == {"gold_slots": 1, "tp": 0, "recall": 0.0}

def test_tokenize_keeps_every_character():
    text = "gia đình , góp phần vào việc gìn giữ môi trường sanh , sạch , đẹp."
    keep = tokenize(text, "keep")
    assert keep == text.split()
    assert [t for t, _, _ in tokenize_with_offsets(text, "keep")] == keep
    split = tokenize(text, "split")
    assert "".join(keep) == "".join(split)
    assert tokenize("nhận.", "split") == ["nhận", "."]
    # offset của chế độ split phải cắt lại đúng chuỗi gốc
    for token, start, end in tokenize_with_offsets(text, "split"):
        assert text[start:end] == token
    for token, start, end in tokenize_with_offsets("nhận.", "keep"):
        assert "nhận."[start:end] == token
    with pytest.raises(ValueError):
        tokenize(text, "bogus")
