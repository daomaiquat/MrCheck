# -*- coding: utf-8 -*-
"""Kiểm thử tầng chọn (common/selection.py) và vòng dò tham số (không cần ERRANT/GPU)."""
import math

from common.selection import SelectionConfig, numbers_multiset, select, zscores
from en.evaluation.tune_selection import picks_for_tau, precompute, search, tau_grid, two_fold
from en.evaluation.oracle import total


def cand(text, src, rank, logp, pll):
    return {"candidate_text": text, "gen_source": src, "beam_rank": rank, "logp_tok": logp, "pll_tok": pll}


def test_numbers_multiset():
    assert numbers_multiset("I paid 1,000 dollars in 2019 and 3.5 more") == numbers_multiset("I paid 1000 dollars in 2019 and 3.5 more")
    assert numbers_multiset("2 cats") != numbers_multiset("3 cats")


def test_zscores():
    assert zscores([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
    z = zscores([0.0, 1.0, 2.0])
    assert abs(sum(z)) < 1e-9 and z[0] < 0 < z[2]


POOL = [cand("He go 2 home.", "original", None, -1.0, -5.0),
        cand("He goes 2 home.", "t5", 0, -0.5, -4.0),
        cand("He went 2 home.", "t5", 1, -0.4, -4.5),
        cand("He goes 3 home.", "t5", 2, -0.1, -3.0)]    # đổi số -> phải bị lọc


def test_select_rerank_filter_margin():
    j, reason, nf = select(POOL, SelectionConfig(w_logp=1, w_pll=0))
    assert (j, reason, nf) == (2, "accepted", 1)           # logp cao nhất trong số hợp lệ
    j, _, _ = select(POOL, SelectionConfig(w_logp=0, w_pll=1))
    assert j == 1                                           # PLL cao nhất trong số hợp lệ
    j, _, _ = select(POOL, SelectionConfig(w_logp=1, w_pll=0, use_multiset=False))
    assert j == 3                                           # tắt lọc thì bản đổi số thắng
    j, reason, _ = select(POOL, SelectionConfig(w_logp=1, w_pll=0, tau=1.0))
    assert (j, reason) == (0, "kept_original_margin")       # margin 0.6 < τ -> giữ câu gốc
    j, _, _ = select(POOL, SelectionConfig(keep_beam0_only=True))
    assert j == 1


def test_select_only_original():
    j, reason, _ = select([POOL[0]], SelectionConfig())
    assert (j, reason) == (0, "no_valid_candidate")


def test_search_finds_margin_and_two_fold():
    # 40 câu, 20 bài. Câu chẵn: beam0 đúng và margin lớn; câu lẻ: câu sạch, beam0 sửa oan với margin nhỏ.
    pools, counts, rows = [], [], []
    for i in range(40):
        good = i % 2 == 0
        pools.append([cand("s", "original", None, -1.0, -5.0),
                      cand("c", "t5", 0, -0.2 if good else -0.9, -4.0 if good else -4.9)])
        counts.append([(0, 0, 1), (1, 0, 0)] if good else [(0, 0, 0), (0, 1, 0)])
        rows.append({"essay_id": f"e{i // 2}"})
    f, cfg = search(pools, counts, list(range(40)), [0, 90], True, False)
    assert f == 1.0 and not math.isinf(cfg.tau)             # τ tách được hai nhóm
    bm = precompute(pools, cfg)
    assert total(counts, picks_for_tau(pools, bm, cfg.tau))["F0.5"] == 1.0
    assert len(tau_grid(bm)) >= 3
    honest = two_fold(rows, pools, counts, [0, 90])
    assert 0.0 <= honest["F0.5"] <= 1.0
