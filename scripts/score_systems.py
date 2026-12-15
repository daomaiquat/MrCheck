# -*- coding: utf-8 -*-
"""
scripts/score_systems.py: score any paragraph-level system on TUNE/FINAL with the same ERRANT evaluator
as runs A/B/C, and compare it with run B/C by a paired bootstrap over essays.

Inputs must use the exported paragraph ids (scripts/export_paragraphs.py), e.g. "1-352420-p00".

Systems:
    --system NAME=FILE   JSONL with para_id + text (or prediction); repeatable
    --corrected FILE     output of scripts/run_selection.py (named <label>_C)
    --cands FILE         output of scripts/generate_candidates.py; top-1 per sentence (named <label>_B)
    our_B / our_C        runs/en/hyp/para_{B,C}.<split>.txt, added automatically when present
Paired bootstrap (1000 resamples, clusters = essays) against our_B and our_C, and between the given systems.

Run from the repo root (conda activate mrcheck-en):
    python scripts/score_systems.py --system lora_sent=outputs/evaluation/t5_lora_v1_sent/final.lora_sent.jsonl
    python scripts/score_systems.py --system base_sent=... --system lora_sent=...
Output: runs/en/compare/<NAME>.<split>.para.json and runs/en/compare/systems.<split>.summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.bootstrap import paired_bootstrap  # noqa: E402
from common.span_merger import merge  # noqa: E402
from en.evaluation.errant_eval import HEADER, evaluate, format_row, per_item_counts  # noqa: E402

DATA_DIR = ROOT / "runs" / "en" / "data"
HYP_DIR = ROOT / "runs" / "en" / "hyp"
OUT_DIR = ROOT / "runs" / "en" / "compare"


def read_jsonl(path: Path):
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def essay_of(para_id: str) -> str:
    return para_id.rsplit("-p", 1)[0]


def load_corrected(path: Path, paras):
    pred = {r["para_id"]: (r["text"] if "text" in r else r["prediction"]) for r in read_jsonl(path)}
    ids = {p["para_id"] for p in paras}
    if pred and not (set(pred) & ids):
        sys.exit(
            f"[STOP] No para_id in {path.name} matches runs/en/data/paragraphs.jsonl "
            f"(example: {next(iter(pred))!r}).\n"
            "       The file was made from old data; re-run it on the exported data (scripts/export_paragraphs.py)."
        )
    missing = [p["para_id"] for p in paras if p["para_id"] not in pred]
    hyps = [pred.get(p["para_id"], p["text"]) for p in paras]  # missing paragraph -> keep source (no edits)
    return hyps, missing


def load_top1(path: Path, paras):
    top = {}
    n_sent = defaultdict(int)
    for r in read_jsonl(path):
        key = (r["para_id"], int(r["sent_id"]))
        n_sent[r["para_id"]] = max(n_sent[r["para_id"]], key[1] + 1)
        if r.get("gen_source") != "original" and r.get("beam_rank") == 0:
            top[key] = r["candidate_text"]
    hyps, bad = [], []
    for p in paras:
        spans = [tuple(s) for s in p["sent_spans"]]
        if p["para_id"] in n_sent and n_sent[p["para_id"]] != len(spans):
            bad.append(p["para_id"])
        choices = [top.get((p["para_id"], k)) for k in range(len(spans))]
        hyps.append(merge(p["text"], spans, choices))
    return hyps, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score paragraph-level systems with the run A/B/C ERRANT evaluator")
    ap.add_argument("--split", default="final", choices=["tune", "final"])
    ap.add_argument("--corrected", type=Path, help="<split>.corrected.jsonl from scripts/run_selection.py")
    ap.add_argument("--system", action="append", default=[], metavar="NAME=FILE",
                    help="extra system: JSONL with para_id + text/prediction, e.g. "
                         "lora_tuned=outputs/evaluation/t5_lora_v1/tuned_predictions.jsonl (repeatable)")
    ap.add_argument("--cands", type=Path, help="<split>.candidates.jsonl from scripts/generate_candidates.py (top-1 = <label>_B)")
    ap.add_argument("--label", default="dp", help="name prefix for --corrected/--cands systems")
    args = ap.parse_args(argv)

    paras = [p for p in read_jsonl(DATA_DIR / "paragraphs.jsonl") if p["split"] == args.split]
    gold = {g["para_id"]: g for g in read_jsonl(DATA_DIR / "paragraphs.gold.jsonl")}
    clean = [gold[p["para_id"]]["n_edits"] == 0 for p in paras]
    clusters = [essay_of(p["para_id"]) for p in paras]

    systems = {}
    notes = {}
    if args.corrected:
        hyps, missing = load_corrected(args.corrected, paras)
        systems[f"{args.label}_C"] = hyps
        notes["missing_paragraphs_in_corrected"] = len(missing)
    for spec in args.system:
        name, _, path = spec.partition("=")
        if not path:
            ap.error(f"--system needs NAME=FILE, got {spec!r}")
        hyps, missing = load_corrected(Path(path), paras)
        systems[name] = hyps
        notes[f"missing_paragraphs_in_{name}"] = len(missing)
    if not systems:
        ap.error("give --corrected and/or --system")
    if args.cands:
        hyps_b, bad = load_top1(args.cands, paras)
        systems[f"{args.label}_B"] = hyps_b
        notes["paragraphs_with_different_sentence_count"] = len(bad)
    for name in ("B", "C"):
        f = HYP_DIR / f"para_{name}.{args.split}.txt"
        if f.exists():
            lines = f.read_text(encoding="utf-8").split("\n")[: len(paras)]
            if len(lines) == len(paras):
                systems[f"our_{name}"] = lines

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results, counts = {}, {}
    print(f"\nSplit {args.split}: {len(paras)} paragraphs | {notes}")
    print(HEADER)
    for name, hyp in systems.items():
        res = evaluate(hyp, args.split, name, unit=".para", out_dir=OUT_DIR)
        changed = [h != p["text"] for h, p in zip(hyp, paras)]
        res["paragraphs_changed"] = sum(changed)
        res["clean_paragraphs_changed"] = f"{sum(c and ch for c, ch in zip(clean, changed))}/{sum(clean)}"
        results[name] = res
        counts[name] = per_item_counts(Path(res["hyp_m2"]), Path(res["ref_m2"]))
        print(format_row(name, res) + f"   changed={res['paragraphs_changed']} clean_changed={res['clean_paragraphs_changed']}")

    pairs = [(f"{args.label}_B", f"{args.label}_C"), ("our_C", f"{args.label}_C"), ("our_B", f"{args.label}_B")]
    extra = [n for n in systems if n not in (f"{args.label}_B", f"{args.label}_C", "our_B", "our_C")]
    pairs += [(base, n) for n in extra for base in ("our_B", "our_C")]
    if len(extra) == 2:
        pairs.append((extra[0], extra[1]))
    boot = {}
    for a, b in pairs:
        if a in counts and b in counts:
            bs = paired_bootstrap(counts[a], counts[b], clusters, n_resamples=1000)
            boot[f"{b} - {a}"] = bs
            print(f"bootstrap {b} - {a}: {json.dumps(bs, ensure_ascii=False)}")

    out = OUT_DIR / f"systems.{args.split}.summary.json"
    out.write_text(json.dumps({"split": args.split, "notes": notes, "results": results, "bootstrap": boot},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
