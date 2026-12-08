"""Tests cho tầng chọn mức slot — hàm thuần, không cần model hay checkpoint."""

from pathlib import Path

import pytest

from vi.evaluation.slot_selection import (Candidate, ConfusionPrior, SentencePool,
                                          apply_edit, tag_to_edit, z_values)


def test_apply_edit_covers_all_four_kinds():
    tokens = ["a", "b", "c"]
    assert apply_edit(tokens, 1, "replace", "X") == ["a", "X", "c"]
    assert apply_edit(tokens, 1, "delete", None) == ["a", "c"]
    assert apply_edit(tokens, 1, "append", "X") == ["a", "b", "X", "c"]
    assert apply_edit(tokens, 1, "insert", "X") == ["a", "X", "b", "c"]
    assert tokens == ["a", "b", "c"]  # không đổi list gốc
    with pytest.raises(ValueError):
        apply_edit(tokens, 0, "nonsense_kind", "x")


def test_tag_to_edit_parses_locked_tag_shapes():
    assert tag_to_edit("DELETE") == ("delete", None)
    assert tag_to_edit("REPLACE_nhà") == ("replace", "nhà")
    assert tag_to_edit("APPEND_thỏa") == ("append", "thỏa")
    with pytest.raises(ValueError):
        tag_to_edit("KEEP")


def test_confusion_prior_ranks_table_pairs_above_floor():
    pairs = [
        {"source": "vsec", "text": "trpng khi đi học", "noise_slots": [
            {"pos": [0, 5], "gold": "trong", "type": "spell", "level": "vsec", "template": "syllable"}]},
        {"source": "vsec", "text": "sạch sẽ khoả châu", "noise_slots": [
            {"pos": [8, 12], "gold": "khóa", "type": "spell", "level": "vsec", "template": "syllable"}]},
    ]
    prior = ConfusionPrior(pairs)
    assert prior.total == 2
    table_logp = prior.logp("trpng", "trong")
    assert table_logp == 0.0  # count 1 / total_w 1
    assert table_logp > prior.logp("trpng", "khácgì")
    assert prior.logp("không_có_trong_bảng", "gìđây") == prior.log_floor
    assert prior.log_floor < 0


def test_z_values_degenerate_pool_returns_zeros():
    assert z_values([1.5, 1.5, 1.5]) == [0.0, 0.0, 0.0]
    z = z_values([1.0, 2.0])
    assert z[0] < 0 < z[1] and abs(z[0] + z[1]) < 1e-9


def _pool(model_keep, candidates, original):
    """Dựng SentencePool: biến thể = áp edit thật lên câu gốc."""
    positions = [{"pos": pos, "keep": keep, "detect": 0.5}
                 for pos, keep in model_keep]
    survivors = []
    for pos, cand in candidates:
        cand.variant = tuple(apply_edit(list(original), pos, cand.kind, cand.payload))
        survivors.append({"pos": pos, "candidate": cand})
    return SentencePool(positions, survivors, tuple(original))


def test_fire_uses_margin_over_keep_and_requires_positive_gap():
    original = ("trpng", "khi")
    # model của ứng viên phải hơn log p_keep(0,9) thì mới qua được margin dương
    good = Candidate("confusion", "replace", "trong", -0.05)
    pool = _pool([(0, 0.9)], [(0, good)], original)
    bank = {tuple(original): -2.0, good.variant: -2.0}
    fired, gap = pool.fire(w1=1.0, margin=0.0, use_pll=True, pll_bank=bank)
    assert [(pos, c.payload) for pos, c in fired] == [(0, "trong")]
    assert gap > 0
    # margin chặn sửa khi model chỉ hơi hơn KEEP
    fired, _ = pool.fire(w1=1.0, margin=abs(gap) + 1e-6, use_pll=True, pll_bank=bank)
    assert fired == []
    # w1 = 0: chỉ PLL — hai giá trị PLL bằng nhau → z_pll triệt tiêu, không sửa
    bank_flat = {key: 0.0 for key in bank}
    fired, gap_flat = pool.fire(w1=0.0, margin=0.0, use_pll=True, pll_bank=bank_flat)
    assert fired == [] and gap_flat == 0.0


def test_fire_without_candidates_never_changes_sentence():
    original = ("đúng", "rồi")
    pool = SentencePool([{"pos": 0, "keep": 0.99, "detect": 0.9}], [], tuple(original))
    fired, gap = pool.fire(4.0, 0.0, True, {})
    assert fired == [] and gap == 0.0


def test_fire_picks_best_candidate_per_position_only():
    original = ("trpng", "khi")
    weak = Candidate("edit1", "replace", "trêg", -8.0)
    strong = Candidate("tag", "replace", "trong", -0.5)
    pool = _pool([(0, 0.1)], [(0, weak), (0, strong)], original)
    bank = {tuple(original): -1.0, weak.variant: -1.0, strong.variant: -1.0}
    fired, _ = pool.fire(w1=2.0, margin=0.0, use_pll=True, pll_bank=bank)
    assert [(pos, c.source) for pos, c in fired] == [(0, "tag")]


def test_bartpho_bank_swaps_fluency_signal(tmp_path: Path) -> None:
    """KEEP và biến thể cùng đọc PLL từ một bank — không trộn hai LM."""
    original = ("trpng", "khi")
    cand = Candidate("confusion", "replace", "trong", -1.0)
    pool = _pool([(0, 0.9)], [(0, cand)], original)
    phobert = {tuple(original): -1.0, cand.variant: -1.0}
    # bank PhoBERT: PLL biến thể tệ hơn gốc → không sửa ở w1 = 0
    fired_phobert, _ = pool.fire(0.0, 0.0, True, phobert)
    assert fired_phobert == []
    # bank BARTpho: PLL biến thể tốt hơn gốc → sửa ở w1 = 0
    bartpho = {tuple(original): -1.0, cand.variant: 2.0}
    fired_bart, _ = pool.fire(0.0, 0.0, True, bartpho)
    assert [(pos, c.payload) for pos, c in fired_bart] == [(0, "trong")]
