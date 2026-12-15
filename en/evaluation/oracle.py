# -*- coding: utf-8 -*-
"""
en/evaluation/oracle.py — Trần của tầng chọn + phân rã khoảng cách so với top-1 (plan I.7 "Oracle")

Với mỗi câu, ERRANT chấm TỪNG ứng viên trong pool so với gold, rồi chọn ứng viên tốt nhất
(tham lam theo F0.5 cộng dồn, giống cách ERRANT chọn người chấm). Từ đó:

1. Trần F0.5 của tầng chọn khi chỉ dùng pool hiện có (Oracle).
2. Trần theo top-k (k = 1..K): K lớn hơn có đáng không (plan I.5.6 "phủ top-K").
3. Phân rã khoảng cách Oracle − top-1 thành:
     (a) GIỮ CÂU GỐC   — oracle chọn câu gốc, top-1 lại sửa (sửa oan)      -> việc của margin τ
     (b) RERANK        — oracle chọn ứng viên beam thấp hơn, top-1 đã sửa   -> việc của rerank
     (c) DÁM SỬA       — top-1 giữ nguyên, nhưng beam sau có bản sửa đúng   -> rerank, ngược chiều τ
   và F0.5 nếu CHỈ sửa được riêng từng phần.

Chạy trên laptop (CPU, khoảng 5 phút):
    python -m en.evaluation.oracle --cands runs/en/candidates/t5.tune.jsonl --split tune
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from en.data.m2_dev_loader import DEFAULT_OUT as DATA_DIR
from en.data.m2_dev_loader import SKIP_TYPES, parse_m2
from en.evaluation.errant_eval import EVAL_DIR, _prf, evaluate, get_annotator

ROOT = Path(__file__).resolve().parents[2]
HYP_DIR = ROOT / "runs" / "en" / "hyp"
Counts = Tuple[int, int, int]   # (TP, FP, FN) của một ứng viên ở một câu


def f05(tp: int, fp: int, fn: int) -> float:
    return _prf(tp, fp, fn)[2]


# ============================================================================
# 1. Logic thuần (không cần ERRANT) — có kiểm thử riêng
# ============================================================================
def top1_index(pool: List[dict]) -> int:
    """Giống t5_generator: ứng viên beam 0 nếu còn trong pool, không thì câu gốc (vị trí 0)."""
    return next((j for j, c in enumerate(pool) if c["beam_rank"] == 0), 0)


def choose_oracle(counts: List[List[Counts]], pools: List[List[dict]],
                  max_rank: Optional[int] = None) -> List[int]:
    """Chọn tham lam theo F0.5 cộng dồn. Hòa thì: ít FP hơn > câu gốc > beam cao hơn.
    max_rank: chỉ xét ứng viên có beam_rank < max_rank (câu gốc luôn được xét)."""
    T = F = N = 0
    picks = []
    for cnts, pool in zip(counts, pools):
        best_j, best_key = 0, None
        for j, ((tp, fp, fn), c) in enumerate(zip(cnts, pool)):
            if max_rank is not None and c["beam_rank"] is not None and c["beam_rank"] >= max_rank:
                continue
            is_orig = c["gen_source"] == "original"
            key = (f05(T + tp, F + fp, N + fn), -fp, is_orig, -(c["beam_rank"] or 0))
            if best_key is None or key > best_key:
                best_j, best_key = j, key
        tp, fp, fn = cnts[best_j]
        T, F, N = T + tp, F + fp, N + fn
        picks.append(best_j)
    return picks


def total(counts: List[List[Counts]], picks: Sequence[int]) -> Dict[str, float]:
    tp = sum(c[j][0] for c, j in zip(counts, picks))
    fp = sum(c[j][1] for c, j in zip(counts, picks))
    fn = sum(c[j][2] for c, j in zip(counts, picks))
    p, r, f = _prf(tp, fp, fn)
    return {"TP": tp, "FP": fp, "FN": fn, "P": p, "R": r, "F0.5": f}


def decompose(counts, pools, top1: Sequence[int], oracle: Sequence[int]) -> Dict[str, dict]:
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, (t, o) in enumerate(zip(top1, oracle)):
        if t == o:
            continue
        t_orig = pools[i][t]["gen_source"] == "original"
        o_orig = pools[i][o]["gen_source"] == "original"
        if o_orig:
            groups["a_giu_cau_goc"].append(i)
        elif t_orig:
            groups["c_dam_sua"].append(i)
        else:
            groups["b_rerank"].append(i)
    out = {}
    base = total(counts, top1)
    for name in ("a_giu_cau_goc", "b_rerank", "c_dam_sua"):
        idx = set(groups.get(name, []))
        mixed = [o if i in idx else t for i, (t, o) in enumerate(zip(top1, oracle))]
        res = total(counts, mixed)
        out[name] = {"sentences": len(idx), "F0.5_if_only_this_fixed": res["F0.5"],
                     "gain": round(res["F0.5"] - base["F0.5"], 4),
                     "dTP": res["TP"] - base["TP"], "dFP": res["FP"] - base["FP"]}
    return out


# ============================================================================
# 2. Chấm từng ứng viên bằng ERRANT
# ============================================================================
def _ref_set(sent) -> set:
    return {(e.start, e.end, e.correction) for e in sent.edits
            if e.coder == 0 and e.type not in SKIP_TYPES and e.type != "noop"}


def candidate_counts(rows: List[dict], pools: List[List[dict]], ref_sents, annotator=None,
                     progress: bool = True) -> List[List[Counts]]:
    annotator = annotator or get_annotator()
    it = range(len(rows))
    if progress:
        try:
            from tqdm import tqdm
            it = tqdm(it, desc="ERRANT chấm ứng viên")
        except ImportError:
            pass
    out = []
    for i in it:
        ref = _ref_set(ref_sents[i])
        orig = annotator.parse(rows[i]["source_tok"], tokenise=False)
        cnts = []
        for c in pools[i]:
            if c["gen_source"] == "original":
                hyp = set()                      # câu gốc: chắc chắn 0 edit
            else:
                cor = annotator.parse(c["candidate_text"], tokenise=True)
                # Giống hệt những gì errant_compare thấy: correction = token nối bằng dấu cách
                # (e.c_str giữ khoảng trắng gốc, vd "goes," thay vì "goes ,"), bỏ edit UNK.
                hyp = {(e.o_start, e.o_end, " ".join(t.text for t in e.c_toks))
                       for e in annotator.annotate(orig, cor) if e.type not in SKIP_TYPES}
            cnts.append((len(hyp & ref), len(hyp - ref), len(ref - hyp)))
        out.append(cnts)
    return out


def save_counts(path: Path, rows, pools, counts) -> None:
    """Lưu TP/FP/FN từng ứng viên -> tune_selection.py dò tham số không cần chạy lại ERRANT."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r, pool, cnts in zip(rows, pools, counts):
            for c, (tp, fp, fn) in zip(pool, cnts):
                fh.write(json.dumps({"sent_id": r["sent_id"], "candidate_text": c["candidate_text"],
                                     "gen_source": c["gen_source"], "tp": tp, "fp": fp, "fn": fn},
                                    ensure_ascii=False) + "\n")


def load_counts(path: Path) -> Dict[Tuple[str, str], Counts]:
    out = {}
    with Path(path).open(encoding="utf-8") as fh:
        for d in map(json.loads, fh):
            out[(d["sent_id"], d["candidate_text"])] = (d["tp"], d["fp"], d["fn"])
    return out


# ============================================================================
# 3. Nạp dữ liệu + chạy
# ============================================================================
def load(cands_path: Path, split: str, data_dir: Path = DATA_DIR):
    with (data_dir / "sentences.jsonl").open(encoding="utf-8") as fh:
        rows = [r for r in map(json.loads, fh) if r["split"] == split]
    by_sent: Dict[str, List[dict]] = defaultdict(list)
    with Path(cands_path).open(encoding="utf-8") as fh:
        for c in map(json.loads, fh):
            by_sent[c["sent_id"]].append(c)
    pools = [by_sent[r["sent_id"]] for r in rows]
    missing = sum(not p for p in pools)
    if missing:
        raise ValueError(f"{missing} câu không có ứng viên — file ứng viên có đúng split {split}?")
    ref = parse_m2(data_dir / f"{split}.m2")
    if len(ref) != len(rows):
        raise ValueError("số câu M2 và sentences.jsonl lệch nhau")
    return rows, pools, ref


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Oracle tầng chọn + phân rã khoảng cách")
    ap.add_argument("--cands", type=Path, default=ROOT / "runs/en/candidates/t5.tune.jsonl")
    ap.add_argument("--split", default="tune", choices=["tune", "final"])
    ap.add_argument("--name", default="oracle_t5")
    args = ap.parse_args(argv)

    rows, pools, ref = load(args.cands, args.split)
    counts = candidate_counts(rows, pools, ref)
    save_counts(EVAL_DIR / f"{args.name}.{args.split}.counts.jsonl", rows, pools, counts)
    top1 = [top1_index(p) for p in pools]
    oracle = choose_oracle(counts, pools)
    K = max((c["beam_rank"] or 0) for p in pools for c in p) + 1

    result = {
        "top1_python": total(counts, top1),
        "oracle_python": total(counts, oracle),
        "oracle_by_k": {k: total(counts, choose_oracle(counts, pools, max_rank=k))["F0.5"] for k in range(1, K + 1)},
        "keep_original_everywhere": total(counts, [0] * len(pools))["F0.5"],
        "decomposition": decompose(counts, pools, top1, oracle),
    }
    # Chấm chính thức bản oracle bằng errant_compare (đối chiếu số Python ở trên)
    HYP_DIR.mkdir(parents=True, exist_ok=True)
    texts = [p[j]["candidate_text"] for p, j in zip(pools, oracle)]
    (HYP_DIR / f"{args.name}.{args.split}.txt").write_text("".join(t + "\n" for t in texts), encoding="utf-8")
    official = evaluate(texts, args.split, args.name)
    result["oracle_official"] = official["correction"]
    (EVAL_DIR / f"{args.name}.{args.split}.analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    t, o = result["top1_python"], result["oracle_python"]
    print(f"\nTop-1 (run B):  F0.5 = {t['F0.5']:.4f}   (TP {t['TP']}, FP {t['FP']}, FN {t['FN']})")
    print(f"Oracle pool:    F0.5 = {o['F0.5']:.4f}   (TP {o['TP']}, FP {o['FP']}, FN {o['FN']})")
    print(f"Oracle chấm chính thức: F0.5 = {official['correction']['F0.5']:.4f}  ({official.get('correction_crosscheck')})")
    print("Oracle theo top-k:", "  ".join(f"k={k}: {v:.4f}" for k, v in result["oracle_by_k"].items()))
    print(f"Giữ nguyên mọi câu: F0.5 = {result['keep_original_everywhere']:.4f}")
    print("\nPhân rã khoảng cách Oracle − top-1 (F0.5 nếu chỉ sửa riêng phần đó):")
    labels = {"a_giu_cau_goc": "(a) giữ câu gốc  -> margin τ",
              "b_rerank": "(b) rerank       -> logp/PLL",
              "c_dam_sua": "(c) dám sửa      -> rerank"}
    for k, v in result["decomposition"].items():
        print(f"  {labels[k]:<30} {v['sentences']:>5} câu   F0.5 {v['F0.5_if_only_this_fixed']:.4f}"
              f"  (+{v['gain']:.4f})   ΔTP {v['dTP']:+d}  ΔFP {v['dFP']:+d}")
    print(f"\nChi tiết: runs/en/eval/{args.name}.{args.split}.analysis.json")
    print(f"TP/FP/FN từng ứng viên: runs/en/eval/{args.name}.{args.split}.counts.jsonl")


if __name__ == "__main__":
    main()
