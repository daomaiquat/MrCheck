# -*- coding: utf-8 -*-
"""
en/evaluation/tune_selection.py — Dò tham số tầng chọn trên TUNE -> run C (plan I.6, I.7, I.8)

Cần có trước:
  runs/en/candidates/t5.tune.jsonl      (t5_generator, đã điền pll_tok bằng en.fluency_scorer)
  runs/en/eval/oracle_t5.tune.counts.jsonl  (en.evaluation.oracle: TP/FP/FN từng ứng viên)

Dò lưới: hướng trọng số θ (w_logp = cos θ, w_pll = sin θ) × τ (theo phân vị margin) × có/không lọc
multiset. Mỗi cấu hình chấm bằng TP/FP/FN đã lưu -> cả lưới chạy vài giây, không cần ERRANT.

In ra bảng:
  B (top-1) · C chỉ margin (beam 0 hay câu gốc) · C đầy đủ · ablation bỏ PLL · ablation bỏ multiset · Oracle
  + ước lượng TRUNG THỰC của C bằng 2-fold theo bài (chọn tham số trên nửa này, đo trên nửa kia):
    số "chọn trên chính TUNE rồi đo trên TUNE" luôn lạc quan.
Cấu hình C tốt nhất được chấm lại CHÍNH THỨC bằng errant_compare và ghi manifest.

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

from common.selection import SelectionConfig, best_and_margin
from en.evaluation.errant_wrapper import EVAL_DIR, _prf, evaluate
from en.evaluation.oracle import choose_oracle, load_counts, top1_index, total

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "runs" / "en" / "data"
SEL_DIR = ROOT / "runs" / "en" / "selection"
HYP_DIR = ROOT / "runs" / "en" / "hyp"
ANGLES = [0, 10, 20, 30, 45, 60, 70, 80, 90]           # độ; 0 = chỉ logp, 90 = chỉ PLL


def load_all(cands: Path, counts_path: Path, split: str):
    with (DATA_DIR / "sentences.jsonl").open(encoding="utf-8") as fh:
        rows = [r for r in map(json.loads, fh) if r["split"] == split]
    by_sent: Dict[str, List[dict]] = defaultdict(list)
    with Path(cands).open(encoding="utf-8") as fh:
        for c in map(json.loads, fh):
            by_sent[c["sent_id"]].append(c)
    pools = [by_sent[r["sent_id"]] for r in rows]
    cmap = load_counts(counts_path)
    counts = []
    for r, pool in zip(rows, pools):
        try:
            counts.append([cmap[(r["sent_id"], c["candidate_text"])] for c in pool])
        except KeyError as e:
            raise SystemExit(f"thiếu TP/FP/FN cho {e} — chạy lại en.evaluation.oracle với đúng file ứng viên")
    has_pll = all(c.get("pll_tok") is not None for p in pools for c in p)
    return rows, pools, counts, has_pll


def precompute(pools, cfg: SelectionConfig):
    """(best, margin, orig) từng câu cho một hướng trọng số / chế độ lọc (τ áp sau)."""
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


def search(pools, counts, idx: Sequence[int], angles, use_multiset: bool, keep_beam0_only: bool):
    """Tìm (F0.5, cfg) tốt nhất trên tập câu idx."""
    best = (-1.0, None)
    sub_pools = [pools[i] for i in idx]
    sub_counts = [counts[i] for i in idx]
    for a in angles:
        cfg = SelectionConfig(w_logp=round(math.cos(math.radians(a)), 4),
                              w_pll=round(math.sin(math.radians(a)), 4),
                              use_multiset=use_multiset, keep_beam0_only=keep_beam0_only)
        bm = precompute(sub_pools, cfg)
        for tau in tau_grid(bm):
            f = total(sub_counts, picks_for_tau(sub_pools, bm, tau))["F0.5"]
            if f > best[0]:
                cfg_t = SelectionConfig(**{**cfg.__dict__, "tau": tau})
                best = (f, cfg_t)
    return best


def evaluate_cfg(pools, counts, idx, cfg: SelectionConfig) -> Dict[str, float]:
    sub = [pools[i] for i in idx]
    bm = precompute(sub, cfg)
    return total([counts[i] for i in idx], picks_for_tau(sub, bm, cfg.tau))


def two_fold(rows, pools, counts, angles, use_multiset=True, keep_beam0_only=False, seed=7) -> Dict[str, float]:
    essays = sorted({r["essay_id"] for r in rows})
    random.Random(seed).shuffle(essays)
    fold_of = {e: k % 2 for k, e in enumerate(essays)}
    folds = [[i for i, r in enumerate(rows) if fold_of[r["essay_id"]] == k] for k in (0, 1)]
    tp = fp = fn = 0
    for k in (0, 1):
        _, cfg = search(pools, counts, folds[1 - k], angles, use_multiset, keep_beam0_only)
        res = evaluate_cfg(pools, counts, folds[k], cfg)
        tp, fp, fn = tp + res["TP"], fp + res["FP"], fn + res["FN"]
    p, r, f = _prf(tp, fp, fn)
    return {"TP": tp, "FP": fp, "FN": fn, "P": p, "R": r, "F0.5": f}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Dò tham số tầng chọn trên TUNE (run C)")
    ap.add_argument("--split", default="tune", choices=["tune"])
    ap.add_argument("--cands", type=Path, default=ROOT / "runs/en/candidates/t5.tune.jsonl")
    ap.add_argument("--counts", type=Path, default=EVAL_DIR / "oracle_t5.tune.counts.jsonl")
    ap.add_argument("--name", default="run_c")
    args = ap.parse_args(argv)

    rows, pools, counts, has_pll = load_all(args.cands, args.counts, args.split)
    angles = ANGLES if has_pll else [0]
    if not has_pll:
        print("⚠️  Chưa có pll_tok -> chỉ dò logp. Chạy `python -m en.fluency_scorer --cands ...` trước.")
    all_idx = list(range(len(rows)))

    table = []

    def add(label, res, cfg=None, honest=None):
        table.append({"label": label, **res, "cfg": cfg.to_dict() if cfg else None,
                      "F0.5_2fold": honest["F0.5"] if honest else None})

    add("B  top-1 (beam 0)", total(counts, [top1_index(p) for p in pools]))
    f, cfg_m = search(pools, counts, all_idx, angles, True, True)
    add("C  chỉ margin (beam 0 / câu gốc)", evaluate_cfg(pools, counts, all_idx, cfg_m), cfg_m,
        two_fold(rows, pools, counts, angles, True, True))
    f, cfg_c = search(pools, counts, all_idx, angles, True, False)
    add("C  rerank + margin + multiset", evaluate_cfg(pools, counts, all_idx, cfg_c), cfg_c,
        two_fold(rows, pools, counts, angles, True, False))
    f, cfg_np = search(pools, counts, all_idx, [0], True, False)
    add("   ablation: bỏ PLL", evaluate_cfg(pools, counts, all_idx, cfg_np), cfg_np,
        two_fold(rows, pools, counts, [0], True, False))
    f, cfg_nm = search(pools, counts, all_idx, angles, False, False)
    add("   ablation: bỏ lọc multiset", evaluate_cfg(pools, counts, all_idx, cfg_nm), cfg_nm,
        two_fold(rows, pools, counts, angles, False, False))
    add("Oracle (trần)", total(counts, choose_oracle(counts, pools)))

    print(f"\n{'':<36}{'TP':>6}{'FP':>6}{'FN':>6}{'P':>8}{'R':>8}{'F0.5':>8}{'F0.5 2-fold':>13}   w_logp  w_pll   τ")
    for t in table:
        cfg = t["cfg"] or {}
        honest = "-" if t["F0.5_2fold"] is None else "%.4f" % t["F0.5_2fold"]
        if not cfg:
            tau_s = ""
        elif cfg.get("tau") is None:
            tau_s = "-inf"
        else:
            tau_s = "%.4f" % cfg["tau"]
        print(f"{t['label']:<36}{t['TP']:>6}{t['FP']:>6}{t['FN']:>6}{t['P']:>8.4f}{t['R']:>8.4f}{t['F0.5']:>8.4f}"
              f"{honest:>13}   {str(cfg.get('w_logp', '')):<7}{str(cfg.get('w_pll', '')):<7}{tau_s}")

    # Chấm chính thức cấu hình C đầy đủ bằng errant_compare
    picks = picks_for_tau(pools, precompute(pools, cfg_c), cfg_c.tau)
    texts = [p[j]["candidate_text"] for p, j in zip(pools, picks)]
    HYP_DIR.mkdir(parents=True, exist_ok=True)
    (HYP_DIR / f"{args.name}.{args.split}.txt").write_text("".join(t + "\n" for t in texts), encoding="utf-8")
    official = evaluate(texts, args.split, args.name)
    c = official["correction"]
    print(f"\nRun C chấm chính thức (errant_compare): P {c['P']:.4f}  R {c['R']:.4f}  F0.5 {c['F0.5']:.4f}"
          f"   ({official.get('correction_crosscheck')})")
    n_changed = sum(p[j]["gen_source"] != "original" for p, j in zip(pools, picks))
    print(f"Số câu được sửa: {n_changed}/{len(pools)}")

    SEL_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"run": f"{args.name}.{args.split}", "candidates": str(args.cands.name),
                "counts": str(args.counts.name), "angles": angles, "chosen": cfg_c.to_dict(),
                "table": table, "official": official["correction"],
                "note": "Tham số chọn trên TUNE. FINAL: chạy đúng một lần với cấu hình 'chosen' (plan I.8)."}
    (SEL_DIR / f"{args.name}.{args.split}.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Manifest: runs/en/selection/{args.name}.{args.split}.manifest.json")


if __name__ == "__main__":
    main()
