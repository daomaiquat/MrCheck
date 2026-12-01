# -*- coding: utf-8 -*-
"""
en/evaluation/tune_selection.py — Dò tham số tầng chọn trên TUNE -> run C (plan I.6, I.7, I.8)

Cần có trước:
  runs/en/candidates/t5.tune.jsonl          (t5_generator, đã điền pll_tok bằng en.fluency_scorer)
  runs/en/eval/oracle_t5.tune.counts.jsonl  (en.evaluation.oracle: TP/FP/FN từng ứng viên)

Ba đặc trưng: logp_tok (T5), pll_tok (GPT-2), −số_token_sửa. Trọng số dò trên lưới simplex
(tổng = 1, bước 0.1) × τ theo phân vị margin × có/không lọc multiset. Mỗi cấu hình chấm bằng
TP/FP/FN đã lưu -> không cần ERRANT, cả lưới chạy chừng một phút.

In ra:
  - Bảng B · C chỉ margin · C đầy đủ · các ablation · Oracle, mỗi dòng kèm F0.5 2-fold
    (chọn tham số trên nửa bài này, đo trên nửa kia — số trung thực; số cột F0.5 thường lạc quan).
  - Bootstrap theo bài 95%: C (dự đoán 2-fold) so với B, có kết luận theo plan I.8.
  - Chấm CHÍNH THỨC cấu hình C tốt nhất bằng errant_compare, ghi manifest.

Chạy:
    python -m en.evaluation.tune_selection --split tune
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from common.evaluation import paired_bootstrap
from common.selection import SelectionConfig, best_and_margin, edit_size
from en.evaluation.errant_wrapper import EVAL_DIR, _prf, evaluate
from en.evaluation.oracle import choose_oracle, load_counts, top1_index, total

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "runs" / "en" / "data"
SEL_DIR = ROOT / "runs" / "en" / "selection"
HYP_DIR = ROOT / "runs" / "en" / "hyp"
FEATURES = ("w_logp", "w_pll", "w_edit")


# ============================================================================
# Nạp dữ liệu
# ============================================================================
def load_all(cands: Path, counts_path: Path, split: str):
    with (DATA_DIR / "sentences.jsonl").open(encoding="utf-8") as fh:
        rows = [r for r in map(json.loads, fh) if r["split"] == split]
    by_sent: Dict[str, List[dict]] = defaultdict(list)
    with Path(cands).open(encoding="utf-8") as fh:
        for c in map(json.loads, fh):
            by_sent[c["sent_id"]].append(c)
    pools = [by_sent[r["sent_id"]] for r in rows]
    for pool in pools:   # tính sẵn số token sửa (đặc trưng thứ ba)
        src = next(c["candidate_text"] for c in pool if c["gen_source"] == "original")
        for c in pool:
            c["n_edit"] = 0 if c["gen_source"] == "original" else edit_size(src, c["candidate_text"])
    cmap = load_counts(counts_path)
    counts = []
    for r, pool in zip(rows, pools):
        try:
            counts.append([cmap[(r["sent_id"], c["candidate_text"])] for c in pool])
        except KeyError as e:
            raise SystemExit(f"thiếu TP/FP/FN cho {e} — chạy lại en.evaluation.oracle với đúng file ứng viên")
    has_pll = all(c.get("pll_tok") is not None for p in pools for c in p)
    return rows, pools, counts, has_pll


# ============================================================================
# Lưới tham số
# ============================================================================
def weight_grid(active: Sequence[str], step: float = 0.1) -> List[Dict[str, float]]:
    """Mọi bộ trọng số không âm, tổng = 1, trên các đặc trưng active (đặc trưng khác = 0)."""
    n = round(1 / step)
    grid = []

    def rec(i: int, left: int, cur: List[int]):
        if i == len(active) - 1:
            vals = cur + [left]
            grid.append({f: 0.0 for f in FEATURES} | {a: round(v * step, 4) for a, v in zip(active, vals)})
            return
        for v in range(left + 1):
            rec(i + 1, left - v, cur + [v])

    rec(0, n, [])
    return grid


def precompute(pools, cfg: SelectionConfig):
    """(best, margin, orig) từng câu cho một bộ trọng số / chế độ lọc (τ áp sau)."""
    out = []
    for p in pools:
        best, margin, _ = best_and_margin(p, cfg)
        orig = next(j for j, c in enumerate(p) if c["gen_source"] == "original")
        out.append((best, margin, orig))
    return out


def picks_for_tau(pools, bm, tau: float) -> List[int]:
    return [best if best is not None and margin >= tau else orig for best, margin, orig in bm]


def tau_grid(bm) -> List[float]:
    ms = sorted(m for b, m, _ in bm if b is not None and not math.isinf(m))
    if not ms:
        return [float("-inf")]
    qs = [ms[min(len(ms) - 1, int(q / 100 * len(ms)))] for q in range(0, 101, 2)]
    return [float("-inf")] + sorted(set(qs)) + [ms[-1] + 1e-9]


def search(pools, counts, idx: Sequence[int], weights: Sequence[Dict[str, float]],
           use_multiset: bool, keep_beam0_only: bool):
    """(F0.5, cfg) tốt nhất trên tập câu idx."""
    best = (-1.0, None)
    sub_pools = [pools[i] for i in idx]
    sub_counts = [counts[i] for i in idx]
    for w in weights:
        cfg = SelectionConfig(**w, use_multiset=use_multiset, keep_beam0_only=keep_beam0_only)
        bm = precompute(sub_pools, cfg)
        # Nhanh: xếp câu theo margin giảm dần; với mỗi τ, các câu margin ≥ τ nhận ứng viên.
        # TP/FP/FN = tổng khi giữ câu gốc hết + cộng dồn chênh lệch của các câu được nhận.
        base = [0, 0, 0]
        deltas = []
        for (b, m, o), cnt in zip(bm, sub_counts):
            for k in range(3):
                base[k] += cnt[o][k]
            if b is not None:
                deltas.append((m, tuple(cnt[b][k] - cnt[o][k] for k in range(3))))
        deltas.sort(key=lambda x: -x[0])
        cum = [(0, 0, 0)]
        for _, d in deltas:
            last = cum[-1]
            cum.append((last[0] + d[0], last[1] + d[1], last[2] + d[2]))
        margins_desc = [m for m, _ in deltas]
        for tau in tau_grid(bm):
            # số câu có margin ≥ τ (margins_desc giảm dần)
            lo, hi = 0, len(margins_desc)
            while lo < hi:
                mid = (lo + hi) // 2
                if margins_desc[mid] >= tau:
                    lo = mid + 1
                else:
                    hi = mid
            tp, fp, fn = (base[k] + cum[lo][k] for k in range(3))
            f = _prf(tp, fp, fn)[2]
            if f > best[0]:
                best = (f, SelectionConfig(**{**cfg.__dict__, "tau": tau}))
    return best


def picks_cfg(pools, idx, cfg: SelectionConfig) -> List[int]:
    sub = [pools[i] for i in idx]
    return picks_for_tau(sub, precompute(sub, cfg), cfg.tau)


def two_fold(rows, pools, counts, weights, use_multiset=True, keep_beam0_only=False, seed=7):
    """Trả về (TP/FP/FN tổng, picks dự đoán ngoài fold cho từng câu)."""
    essays = sorted({r["essay_id"] for r in rows})
    random.Random(seed).shuffle(essays)
    fold_of = {e: k % 2 for k, e in enumerate(essays)}
    folds = [[i for i, r in enumerate(rows) if fold_of[r["essay_id"]] == k] for k in (0, 1)]
    picks = [0] * len(rows)
    for k in (0, 1):
        _, cfg = search(pools, counts, folds[1 - k], weights, use_multiset, keep_beam0_only)
        for i, j in zip(folds[k], picks_cfg(pools, folds[k], cfg)):
            picks[i] = j
    return total(counts, picks), picks


# ============================================================================
# Chạy
# ============================================================================
def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Dò tham số tầng chọn trên TUNE (run C)")
    ap.add_argument("--split", default="tune", choices=["tune"])
    ap.add_argument("--cands", type=Path, default=ROOT / "runs/en/candidates/t5.tune.jsonl")
    ap.add_argument("--counts", type=Path, default=EVAL_DIR / "oracle_t5.tune.counts.jsonl")
    ap.add_argument("--name", default="run_c")
    ap.add_argument("--step", type=float, default=0.1, help="bước lưới trọng số")
    args = ap.parse_args(argv)

    rows, pools, counts, has_pll = load_all(args.cands, args.counts, args.split)
    all_feats = ["w_logp", "w_pll", "w_edit"] if has_pll else ["w_logp", "w_edit"]
    if not has_pll:
        print("⚠️  Chưa có pll_tok -> bỏ PLL. Chạy `python -m en.fluency_scorer --cands ...` trước.")
    W = lambda feats: weight_grid(feats, args.step)   # noqa: E731
    all_idx = list(range(len(rows)))
    top1 = [top1_index(p) for p in pools]

    variants = [
        # nhãn,                           đặc trưng,                         multiset, chỉ beam 0
        ("C  chỉ margin (beam 0 / câu gốc)", all_feats, True, True),
        ("C  đầy đủ (logp+PLL+edit, multiset)", all_feats, True, False),
        ("   ablation: bỏ PLL", [f for f in all_feats if f != "w_pll"], True, False),
        ("   ablation: bỏ số token sửa (= C v1)", [f for f in all_feats if f != "w_edit"], True, False),
        ("   ablation: bỏ lọc multiset", all_feats, False, False),
        ("   chỉ số token sửa", ["w_edit"], True, False),
    ]
    table = [{"label": "B  top-1 (beam 0)", **total(counts, top1), "cfg": None, "F0.5_2fold": None}]
    chosen, honest_picks = None, None
    for label, feats, ms, b0 in variants:
        _, cfg = search(pools, counts, all_idx, W(feats), ms, b0)
        res2, picks2 = two_fold(rows, pools, counts, W(feats), ms, b0)
        table.append({"label": label, **total(counts, picks_cfg(pools, all_idx, cfg)),
                      "cfg": cfg.to_dict(), "F0.5_2fold": res2["F0.5"]})
        if label.startswith("C  đầy đủ"):
            chosen, honest_picks = cfg, picks2
        print(f"  xong: {label.strip()}")
    table.append({"label": "Oracle (trần)", **total(counts, choose_oracle(counts, pools)),
                  "cfg": None, "F0.5_2fold": None})

    print(f"\n{'':<40}{'TP':>6}{'FP':>6}{'FN':>6}{'P':>8}{'R':>8}{'F0.5':>8}{'2-fold':>8}"
          f"   {'w_logp':>6} {'w_pll':>6} {'w_edit':>6} {'τ':>8}")
    for t in table:
        cfg = t["cfg"] or {}
        honest = "-" if t["F0.5_2fold"] is None else "%.4f" % t["F0.5_2fold"]
        tau_s = "" if not cfg else ("-inf" if cfg.get("tau") is None else "%.4f" % cfg["tau"])
        ws = "".join(f" {cfg[f]:>6}" if cfg else " " * 7 for f in FEATURES)
        print(f"{t['label']:<40}{t['TP']:>6}{t['FP']:>6}{t['FN']:>6}{t['P']:>8.4f}{t['R']:>8.4f}"
              f"{t['F0.5']:>8.4f}{honest:>8}  {ws} {tau_s:>8}")

    # Bootstrap theo bài: C (dự đoán 2-fold, trung thực) so với B
    cb = [c[j] for c, j in zip(counts, top1)]
    cc = [c[j] for c, j in zip(counts, honest_picks)]
    bs = paired_bootstrap(cb, cc, [r["essay_id"] for r in rows], n_resamples=1000)
    verdict = ("C TỐT HƠN B có ý nghĩa (khoảng tin cậy của hiệu không chứa 0)" if bs["diff_lo"] > 0
               else "CHƯA kết luận được C hơn B (khoảng tin cậy của hiệu chứa 0)")
    print(f"\nBootstrap 95% theo bài ({bs['n_clusters']} bài, {bs['n_resamples']} lần), C dùng dự đoán 2-fold:")
    print(f"  B = {bs['A']:.4f} [{bs['A_lo']:.4f}, {bs['A_hi']:.4f}]")
    print(f"  C = {bs['B']:.4f} [{bs['B_lo']:.4f}, {bs['B_hi']:.4f}]")
    print(f"  C − B = {bs['diff']:+.4f} [{bs['diff_lo']:+.4f}, {bs['diff_hi']:+.4f}]   p(C ≤ B) = {bs['p_B_not_better']}")
    print(f"  -> {verdict}")

    # Chấm chính thức cấu hình C đầy đủ (chọn trên toàn TUNE)
    picks = picks_cfg(pools, all_idx, chosen)
    texts = [p[j]["candidate_text"] for p, j in zip(pools, picks)]
    HYP_DIR.mkdir(parents=True, exist_ok=True)
    (HYP_DIR / f"{args.name}.{args.split}.txt").write_text("".join(t + "\n" for t in texts), encoding="utf-8")
    official = evaluate(texts, args.split, args.name)
    c = official["correction"]
    print(f"\nRun C chấm chính thức (errant_compare): P {c['P']:.4f}  R {c['R']:.4f}  F0.5 {c['F0.5']:.4f}"
          f"   ({official.get('correction_crosscheck')})")
    print(f"Số câu được sửa: {sum(p[j]['gen_source'] != 'original' for p, j in zip(pools, picks))}/{len(pools)}")

    SEL_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"run": f"{args.name}.{args.split}", "candidates": args.cands.name, "counts": args.counts.name,
                "weight_step": args.step, "chosen": chosen.to_dict(), "table": table,
                "bootstrap_C_vs_B": bs, "official": official["correction"],
                "note": "Tham số chọn trên TUNE. FINAL: chạy đúng một lần với cấu hình 'chosen' (plan I.8)."}
    (SEL_DIR / f"{args.name}.{args.split}.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Manifest: runs/en/selection/{args.name}.{args.split}.manifest.json")


if __name__ == "__main__":
    main()
