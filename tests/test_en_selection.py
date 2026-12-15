# -*- coding: utf-8 -*-
"""Kiểm thử tầng chọn (common/margin_selection.py) và vòng dò tham số (không cần ERRANT/GPU)."""
import math

from common.bootstrap import paired_bootstrap
from common.margin_selection import SelectionConfig, edit_size, numbers_multiset, select, zscores
from en.evaluation.tune_selection import picks_for_tau, precompute, search, tau_grid, two_fold, weight_grid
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
    W = weight_grid(["w_logp", "w_pll"], 0.5)
    assert len(W) == 3 and all(abs(w["w_logp"] + w["w_pll"] - 1) < 1e-9 and w["w_edit"] == 0 for w in W)
    f, cfg = search(pools, counts, list(range(40)), W, True, False)
    assert f == 1.0 and not math.isinf(cfg.tau)             # τ tách được hai nhóm
    bm = precompute(pools, cfg)
    assert total(counts, picks_for_tau(pools, bm, cfg.tau))["F0.5"] == 1.0
    assert len(tau_grid(bm)) >= 3
    honest, picks = two_fold(rows, pools, counts, W)
    assert 0.0 <= honest["F0.5"] <= 1.0 and len(picks) == 40


def test_search_matches_brute_force():
    import random
    rnd = random.Random(3)
    pools, counts = [], []
    for i in range(60):
        pools.append([cand("s", "original", None, rnd.uniform(-2, 0), rnd.uniform(-6, -3))] +
                     [cand(f"c{k}", "t5", k, rnd.uniform(-2, 0), rnd.uniform(-6, -3)) for k in range(3)])
        counts.append([(0, 0, rnd.randint(0, 2))] + [(rnd.randint(0, 1), rnd.randint(0, 1), rnd.randint(0, 1)) for _ in range(3)])
    W = weight_grid(["w_logp", "w_pll"], 0.25)
    f, cfg = search(pools, counts, list(range(60)), W, False, False)
    brute = max(total(counts, picks_for_tau(pools, precompute(pools, SelectionConfig(**w, use_multiset=False)), t))["F0.5"]
                for w in W for t in tau_grid(precompute(pools, SelectionConfig(**w, use_multiset=False))))
    assert f == brute


def test_edit_size():
    assert edit_size("He go to school.", "He goes to school.") == 1
    assert edit_size("He go to school.", "He go to school.") == 0
    assert edit_size("I like it.", "I really like it a lot.") == 3


def test_edit_feature_prefers_minimal():
    pool = [cand("He go home.", "original", None, -1.0, -5.0),
            cand("He goes home.", "t5", 0, -0.5, -4.0),
            cand("Yesterday he went back home.", "t5", 1, -0.5, -4.0)]
    j, _, _ = select(pool, SelectionConfig(w_logp=0, w_pll=0, w_edit=1))
    assert j == 1


def test_paired_bootstrap():
    a = [(1, 1, 1)] * 50
    b = [(2, 0, 0)] * 50
    bs = paired_bootstrap(a, b, [f"e{i // 5}" for i in range(50)], n_resamples=200)
    assert bs["diff"] > 0 and bs["diff_lo"] > 0 and bs["p_B_not_better"] == 0.0
    same = paired_bootstrap(a, a, [f"e{i // 5}" for i in range(50)], n_resamples=50)
    assert same["diff"] == 0 and same["diff_lo"] == 0 == same["diff_hi"]
