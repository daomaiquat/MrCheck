"""Test sinh nhiễu kiểu VSEC — bất biến roundtrip, semantics slot, tái lập."""

import random
from collections import Counter

import pytest

from vi.data.gector_tags import tokenize_with_offsets
from vi.data.spelling_dataset import rebuild_clean_text
from vi.data.vsec_style_noise import (
    DEFAULT_OP_MIX,
    OP_DUPLICATE,
    OP_OMIT,
    OP_REPLACE,
    build_confusion_table,
    corrupt_sentence,
    generate,
    split_token_edges,
)
from vi.evaluation.slot_metrics import vsec_slots


@pytest.fixture
def table():
    return {"thể": Counter({"thế": 1}), "nên": Counter({"lên": 1}),
            "giá": Counter({"gía": 1}), "khóa": Counter({"khoá": 1})}


def _pair(para_id, text, target, slots=None):
    rec = {"para_id": para_id, "source": "vsec", "template": "syllable",
           "sent_idx": 0, "text": text, "target": target}
    if slots is not None:
        rec["noise_slots"] = slots
    return rec


# ---------------------------------------------------------------- bảng nhầm lẫn
def test_confusion_table_only_from_vsec_train_slots():
    rows = [
        _pair("a", "đúng thế rồi", "đúng thể rồi", [{"pos": [5, 8], "type": "spell", "level": "vsec", "template": "syllable", "gold": "thể"}]),
        _pair("b", "thiếu từ", "thiếu từ", [{"pos": [0, 6], "type": "spell", "level": "vsec", "template": "syllable_delete", "gold": ""}]),
        _pair("c", "giá cả", "giá cả", [{"pos": [0, 3], "type": "spell", "level": "vsec", "template": "syllable", "gold": "giá cả"}]),
        {"para_id": "d", "source": "wiki_spell", "template": "spell_A", "sent_idx": 0,
         "text": "nên đi", "target": "nên đi", "noise_slots": [{"pos": [0, 3], "type": "spell", "level": "wiki", "template": "syllable", "gold": "nên"}]},
    ]
    table = build_confusion_table(rows)
    assert table == {"thể": {"thế": 1}}


def test_confusion_table_drops_identity_pairs():
    rows = [_pair("a", "giá", "giá", [{"pos": [0, 3], "type": "spell", "level": "vsec", "template": "syllable", "gold": "giá"}])]
    assert build_confusion_table(rows) == {}


# ---------------------------------------------------------------- roundtrip
def test_corrupt_roundtrip_restores_base(table):
    base = "học sinh cần nên ôn thể để thi tốt hơn mỗi ngày một"
    for seed in range(20):
        rng = random.Random(seed)
        result = corrupt_sentence(base, table, rng)
        if result is None:
            continue
        text, slots = result
        assert rebuild_clean_text(text, slots) == base
        assert [s["pos"][0] for s in slots] == sorted(s["pos"][0] for s in slots)
        for left, right in zip(slots, slots[1:]):
            assert left["pos"][1] <= right["pos"][0]


def test_corrupt_deterministic_given_seed(table):
    base = "học sinh cần nên ôn thể để thi tốt hơn mỗi ngày một"
    first = corrupt_sentence(base, table, random.Random(7))
    second = corrupt_sentence(base, table, random.Random(7))
    assert first == second


def test_corrupt_skips_too_short_or_unreplaceable(table):
    assert corrupt_sentence("đi thôi", table, random.Random(0)) is None
    assert corrupt_sentence("một hai ba bốn năm sáu bảy", table, random.Random(0)) is None


# ---------------------------------------------------------------- semantics từng phép
def test_replace_keeps_punct_and_case(table):
    base = "thể Khóa học."
    rng = random.Random(3)
    for _ in range(20):
        result = corrupt_sentence(base, table, rng)
        if result and any(s["gold"] == "Khóa" for s in result[1]):
            slot = next(s for s in result[1] if s["gold"] == "Khóa")
            assert result[0][slot["pos"][0]:slot["pos"][1]] == "Khoá"
            break


def test_duplicate_slot_covers_space_and_copy(table):
    base = "sinh viên nên ôn thể đều mỗi ngày"
    rng = random.Random(11)
    found = False
    for _ in range(40):
        result = corrupt_sentence(base, table, rng, rate=0.5, op_mix={OP_DUPLICATE: 1.0})
        if result is None:
            continue
        text, slots = result
        for slot in slots:
            if slot["gold"] == "":
                span = text[slot["pos"][0]:slot["pos"][1]]
                assert span.startswith(" ") and span[1:].split()[0] in base
                found = True
        if found:
            break
    assert found


def test_omit_slot_anchors_previous_token(table):
    base = "học sinh nên ôn thể mỗi ngày"
    rng = random.Random(5)
    found = False
    for _ in range(40):
        result = corrupt_sentence(base, table, rng, rate=0.5, op_mix={OP_OMIT: 1.0})
        if result is None:
            continue
        text, slots = result
        for slot in slots:
            if " " in slot["gold"]:
                anchor, omitted = slot["gold"].split(" ", 1)
                assert text[slot["pos"][0]:slot["pos"][1]] == anchor
                assert omitted not in text.split()
                found = True
        if found:
            break
    assert found


def test_generated_records_score_with_vsec_slots(table):
    bases = [
        {"para_id": f"gen_{i:02d}", "text": "học sinh cần nên ôn thể để thi tốt hơn mỗi ngày"}
        for i in range(5)
    ]
    records = generate(bases, table, random.Random(2), rate=0.3)
    assert records
    for rec in records:
        assert rec["source"] == "vsec_style"
        assert rec["target"] in rec["text"] or rec["text"] != rec["target"]
        # mọi slot chạm đúng một token nguồn — tương thích scorer VsecScorer/seen_pairs
        projected = vsec_slots(rec, "keep")
        assert projected
        assert rebuild_clean_text(rec["text"], rec["noise_slots"]) == rec["target"]


def test_split_token_edges():
    assert split_token_edges("hoạch.") == ("", "hoạch", ".")
    assert split_token_edges("(giá") == ("(", "giá", "")
    assert split_token_edges("Hóa,") == ("", "Hóa", ",")
