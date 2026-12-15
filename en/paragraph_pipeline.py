# -*- coding: utf-8 -*-
"""
en/paragraph_pipeline.py — Chạy hệ thống ở MỨC ĐOẠN: tách câu -> sinh ứng viên -> chọn -> ghép (plan I.2, I.7)

Hai lệnh:

  prepare   Tách mọi đoạn (paragraphs.jsonl) thành câu bằng common/sentence_splitter,
            ghi runs/en/data/para_sentences.jsonl (para_id, sent_id, split, source_text, start, end).
            -> đưa file này lên Colab để T5 sinh ứng viên (--input ... --tag t5_para).

  assemble  Với một split: ghép đoạn theo 3 cấu hình rồi chấm ERRANT mức đoạn:
              A  ghép nguyên văn (kiểm vòng tách–ghép; phải ra 0 edit)
              B  top-1 của T5 cho từng câu
              C  tầng chọn với cấu hình đã khóa từ TUNE (runs/en/selection/run_c.tune.manifest.json)
            + kiểm bất biến I.4.5 cho từng đoạn, sanity "gold vs gold" = 1.0,
            + tỷ lệ đoạn SẠCH bị sửa (đoạn gold không có edit nào),
            + bootstrap theo bài: C so với B.

Chạy:
    python -m en.paragraph_pipeline prepare
    (Colab) python -m en.candidate_generators.t5_beam_generator --input runs/en/data/para_sentences.jsonl --split tune --tag t5_para
    python -m en.gpt2_fluency --cands runs/en/candidates/t5_para.tune.jsonl
    python -m en.paragraph_pipeline assemble --split tune
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from common.bootstrap import paired_bootstrap
from common.span_merger import check_invariants, merge
from common.margin_selection import SelectionConfig, select
from en.evaluation.errant_eval import evaluate, per_item_counts

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "runs" / "en" / "data"
CAND_DIR = ROOT / "runs" / "en" / "candidates"
HYP_DIR = ROOT / "runs" / "en" / "hyp"
SEL_DIR = ROOT / "runs" / "en" / "selection"


def essay_of(para_id: str) -> str:
    return para_id.rsplit("-p", 1)[0]


def read_jsonl(path: Path) -> List[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


# ============================================================================
# prepare
# ============================================================================
def prepare(data_dir: Path = DATA_DIR) -> dict:
    paras = read_jsonl(data_dir / "paragraphs.jsonl")
    n = 0
    with (data_dir / "para_sentences.jsonl").open("w", encoding="utf-8") as fh:
        for p in paras:
            for k, (s, e) in enumerate(p["sent_spans"]):
                fh.write(json.dumps({"para_id": p["para_id"], "essay_id": essay_of(p["para_id"]),
                                     "sent_id": f"{p['para_id']}-s{k:02d}", "split": p["split"],
                                     "source_text": p["text"][s:e], "start": s, "end": e},
                                    ensure_ascii=False) + "\n")
                n += 1
    by_split = defaultdict(int)
    for p in paras:
        by_split[p["split"]] += len(p["sent_spans"])
    return {"paragraphs": len(paras), "sentences": n, "sentences_by_split": dict(by_split)}


# ============================================================================
# assemble
# ============================================================================
def load_config(path: Path) -> SelectionConfig:
    chosen = json.loads(Path(path).read_text(encoding="utf-8"))["chosen"]
    if chosen.get("tau") is None:
        chosen["tau"] = float("-inf")
    return SelectionConfig(**chosen)


def build_choices(paras: List[dict], pools: Dict[str, List[dict]], cfg: SelectionConfig) -> Dict[str, List[List]]:
    """Trả về {"A": [...], "B": [...], "C": [...]}: mỗi phần tử là list lựa chọn (None = giữ câu gốc)."""
    out = {"A": [], "B": [], "C": []}
    for p in paras:
        a, b, c = [], [], []
        for k in range(len(p["sent_spans"])):
            pool = pools.get(f"{p['para_id']}-s{k:02d}")
            a.append(None)
            if not pool:
                b.append(None)
                c.append(None)
                continue
            top = next((x for x in pool if x["beam_rank"] == 0), None)
            b.append(top["candidate_text"] if top else None)
            j, _, _ = select(pool, cfg)
            c.append(None if pool[j]["gen_source"] == "original" else pool[j]["candidate_text"])
        out["A"].append(a)
        out["B"].append(b)
        out["C"].append(c)
    return out


def assemble(split: str, cands: Path, config: Path, data_dir: Path = DATA_DIR) -> dict:
    paras = [p for p in read_jsonl(data_dir / "paragraphs.jsonl") if p["split"] == split]
    gold = {g["para_id"]: g for g in read_jsonl(data_dir / "paragraphs.gold.jsonl")}
    pools: Dict[str, List[dict]] = defaultdict(list)
    for c in read_jsonl(cands):
        pools[c["sent_id"]].append(c)
    cfg = load_config(config)

    # Bất biến I.4.5 cho từng đoạn
    bad = {p["para_id"]: errs for p in paras if (errs := check_invariants(p["text"], [tuple(s) for s in p["sent_spans"]]))}
    choices = build_choices(paras, pools, cfg)
    hyps = {name: [merge(p["text"], [tuple(s) for s in p["sent_spans"]], ch) for p, ch in zip(paras, chs)]
            for name, chs in choices.items()}
    a_identical = sum(h == p["text"] for h, p in zip(hyps["A"], paras))

    HYP_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    clean = [gold[p["para_id"]]["n_edits"] == 0 for p in paras]
    for name in ("A", "B", "C"):
        (HYP_DIR / f"para_{name}.{split}.txt").write_text("".join(h + "\n" for h in hyps[name]), encoding="utf-8")
        res = evaluate(hyps[name], split, f"para_{name}", unit=".para")
        changed = [h != p["text"] for h, p in zip(hyps[name], paras)]
        res["paragraphs_changed"] = sum(changed)
        res["clean_paragraphs"] = sum(clean)
        res["clean_paragraphs_changed"] = sum(c and ch for c, ch in zip(clean, changed))
        results[name] = res
    gold_res = evaluate([gold[p["para_id"]]["gold_text"] for p in paras], split, "para_gold", unit=".para", check=False)

    cb = per_item_counts(Path(results["B"]["hyp_m2"]), Path(results["B"]["ref_m2"]))
    cc = per_item_counts(Path(results["C"]["hyp_m2"]), Path(results["C"]["ref_m2"]))
    bs = paired_bootstrap(cb, cc, [essay_of(p["para_id"]) for p in paras], n_resamples=1000)
    return {"split": split, "paragraphs": len(paras), "invariant_failures": bad, "A_identical": a_identical,
            "config": cfg.to_dict(), "results": results, "gold_sanity": gold_res["correction"],
            "bootstrap_C_vs_B": bs, "sentences_without_candidates":
                sum(1 for p in paras for k in range(len(p["sent_spans"])) if f"{p['para_id']}-s{k:02d}" not in pools)}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Hệ thống mức đoạn: prepare / assemble")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    a = sub.add_parser("assemble")
    a.add_argument("--split", default="tune", choices=["tune", "final"])
    a.add_argument("--cands", type=Path)
    a.add_argument("--config", type=Path, default=SEL_DIR / "run_c.tune.manifest.json")
    args = ap.parse_args(argv)

    if args.cmd == "prepare":
        print(json.dumps(prepare(), ensure_ascii=False, indent=2))
        print("Đã ghi runs/en/data/para_sentences.jsonl -> đưa lên Colab sinh ứng viên (--tag t5_para)")
        return

    if args.split == "final":
        print("⚠️  Đang chạy FINAL. Plan I.8: chỉ chạy MỘT lần với cấu hình đã khóa.")
    cands = args.cands or CAND_DIR / f"t5_para.{args.split}.jsonl"
    out = assemble(args.split, cands, args.config)

    print(f"\nMức đoạn — {args.split}: {out['paragraphs']} đoạn")
    print(f"Bất biến tách–ghép: {'ĐẠT' if not out['invariant_failures'] else 'LỖI ' + str(len(out['invariant_failures'])) + ' đoạn'};"
          f" run A trả về đúng văn bản gốc: {out['A_identical']}/{out['paragraphs']}")
    if out["sentences_without_candidates"]:
        print(f"⚠️  {out['sentences_without_candidates']} câu không có ứng viên (giữ câu gốc) — file ứng viên đúng split chưa?")
    g = out["gold_sanity"]
    print(f"Sanity gold vs gold: F0.5 = {g['F0.5']:.4f} (phải = 1.0)\n")
    print(f"{'':<6}{'TP':>6}{'FP':>6}{'FN':>6}{'P':>8}{'R':>8}{'F0.5':>8}{'dF0.5':>8}   đoạn bị sửa   đoạn sạch bị sửa")
    for name, res in out["results"].items():
        c, d = res["correction"], res["detection"]
        print(f"{name:<6}{c['TP']:>6}{c['FP']:>6}{c['FN']:>6}{c['P']:>8.4f}{c['R']:>8.4f}{c['F0.5']:>8.4f}{d['F0.5']:>8.4f}"
              f"   {res['paragraphs_changed']:>5}/{out['paragraphs']:<6}  {res['clean_paragraphs_changed']:>4}/{res['clean_paragraphs']}")
    bs = out["bootstrap_C_vs_B"]
    verdict = "C TỐT HƠN B có ý nghĩa" if bs["diff_lo"] > 0 else (
        "C KÉM HƠN B có ý nghĩa" if bs["diff_hi"] < 0 else "CHƯA kết luận được (khoảng tin cậy chứa 0)")
    print(f"\nBootstrap 95% theo bài: C − B = {bs['diff']:+.4f} [{bs['diff_lo']:+.4f}, {bs['diff_hi']:+.4f}]"
          f"  p(C ≤ B) = {bs['p_B_not_better']}  -> {verdict}")
    SEL_DIR.mkdir(parents=True, exist_ok=True)
    path = SEL_DIR / f"para.{args.split}.manifest.json"
    path.write_text(json.dumps({**out, "candidates": str(cands.name), "config_from": str(args.config.name)},
                               ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Manifest: runs/en/selection/{path.name}")


if __name__ == "__main__":
    main()
