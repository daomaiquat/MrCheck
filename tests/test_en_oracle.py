# -*- coding: utf-8 -*-
"""Kiểm thử logic Oracle (không cần ERRANT)."""
from en.evaluation.oracle import choose_oracle, decompose, top1_index, total


def c(src, rank):
    return {"gen_source": src, "beam_rank": rank}


# 4 câu, pool: [câu gốc, beam0, beam1]
POOLS = [
    [c("original", None), c("t5", 0), c("t5", 1)],   # câu 1: beam1 đúng, beam0 sai  -> (b) rerank
    [c("original", None), c("t5", 0)],               # câu 2: câu sạch, beam0 sửa oan -> (a) giữ câu gốc
    [c("original", None), c("t5", 1)],               # câu 3: top-1 giữ nguyên, beam1 đúng -> (c) dám sửa
    [c("original", None), c("t5", 0)],               # câu 4: top-1 đã đúng
]
COUNTS = [
    [(0, 0, 1), (0, 1, 1), (1, 0, 0)],
    [(0, 0, 0), (0, 1, 0)],
    [(0, 0, 1), (1, 0, 0)],
    [(0, 0, 1), (1, 0, 0)],
]


def test_top1_index():
    assert [top1_index(p) for p in POOLS] == [1, 1, 0, 1]


def test_oracle_and_decompose():
    top1 = [top1_index(p) for p in POOLS]
    oracle = choose_oracle(COUNTS, POOLS)
    assert oracle == [2, 0, 1, 1]
    assert total(COUNTS, oracle)["F0.5"] == 1.0
    t = total(COUNTS, top1)
    assert (t["TP"], t["FP"], t["FN"]) == (1, 2, 2)
    d = decompose(COUNTS, POOLS, top1, oracle)
    assert {k: v["sentences"] for k, v in d.items()} == {"a_giu_cau_goc": 1, "b_rerank": 1, "c_dam_sua": 1}
    assert d["a_giu_cau_goc"]["dFP"] == -1 and d["a_giu_cau_goc"]["dTP"] == 0
    assert d["b_rerank"]["dTP"] == 1 and d["b_rerank"]["dFP"] == -1
    assert all(v["gain"] > 0 for v in d.values())


def test_oracle_top_k_limit():
    # chỉ cho beam 0: câu 1 và 3 không chọn được beam1 -> oracle lùi về câu gốc
    picks = choose_oracle(COUNTS, POOLS, max_rank=1)
    assert picks[0] == 0 and picks[2] == 0


def test_tie_prefers_original():
    pools = [[c("original", None), c("t5", 0)]]
    assert choose_oracle([[(0, 0, 0), (0, 0, 0)]], pools) == [0]
