# -*- coding: utf-8 -*-
"""
en/run_final.py — Chạy FINAL ĐÚNG MỘT LẦN với cấu hình đã khóa từ TUNE (plan I.8)

Cần có trước (đều không dùng gold FINAL):
  runs/en/selection/run_c.tune.manifest.json   cấu hình đã khóa (tune_selection)
  runs/en/candidates/t5.final.jsonl            ứng viên câu M2 FINAL, đã điền pll_tok
  runs/en/candidates/t5_para.final.jsonl       ứng viên câu tách từ đoạn FINAL, đã điền pll_tok
  runs/en/data/final.para.m2 ...               (paragraph_builder --refs)

Làm trong một lần chạy:
  Mức câu : ERRANT chấm từng ứng viên -> B, C (và mọi biến thể/ablation đã khóa trên TUNE), Oracle;
            B và C chấm CHÍNH THỨC bằng errant_compare; bootstrap theo bài C so với B.
  Mức đoạn: A / B / C + đoạn sạch bị sửa + bootstrap (paragraph_pipeline.assemble).
Ghi runs/en/final/results.json + RESULTS.md (bảng dán thẳng vào report) và KHÓA:
chạy lại sẽ bị từ chối (trừ --force, và khi đó phải ghi rõ lý do trong report).

Chạy:
    python -m en.run_final
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

from common.bootstrap import paired_bootstrap
from common.margin_selection import SelectionConfig
from en.evaluation.errant_eval import evaluate
from en.evaluation.oracle import candidate_counts, choose_oracle, load, top1_index, total
from en.evaluation.tune_selection import picks_cfg
from en import paragraph_pipeline

ROOT = Path(__file__).resolve().parents[1]
CAND_DIR = ROOT / "runs" / "en" / "candidates"
SEL_DIR = ROOT / "runs" / "en" / "selection"
FINAL_DIR = ROOT / "runs" / "en" / "final"
HYP_DIR = ROOT / "runs" / "en" / "hyp"


def cfg_from(d: dict) -> SelectionConfig:
    d = dict(d)
    if d.get("tau") is None:
        d["tau"] = float("-inf")
    return SelectionConfig(**d)


def check_pll(path: Path) -> None:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if json.loads(line).get("pll_tok") is None:
                raise SystemExit(f"{path.name} chưa có pll_tok -> chạy: python -m en.gpt2_fluency --cands {path}")


def sentence_level(cands: Path, manifest: dict) -> dict:
    rows, pools, ref = load(cands, "final")
    counts = candidate_counts(rows, pools, ref)
    idx = list(range(len(rows)))
    top1 = [top1_index(p) for p in pools]

    table = [{"label": "B  top-1 (beam 0)", **total(counts, top1)}]
    picks_c = None
    for t in manifest["table"]:
        if not t.get("cfg"):
            continue
        picks = picks_cfg(pools, idx, cfg_from(t["cfg"]))
        table.append({"label": t["label"], **total(counts, picks), "cfg": t["cfg"]})
        if t["cfg"] == manifest["chosen"] and picks_c is None:
            picks_c = picks
    table.append({"label": "Oracle (trần)", **total(counts, choose_oracle(counts, pools))})

    texts_b = [p[j]["candidate_text"] for p, j in zip(pools, top1)]
    texts_c = [p[j]["candidate_text"] for p, j in zip(pools, picks_c)]
    HYP_DIR.mkdir(parents=True, exist_ok=True)
    (HYP_DIR / "final_B.final.txt").write_text("".join(t + "\n" for t in texts_b), encoding="utf-8")
    (HYP_DIR / "final_C.final.txt").write_text("".join(t + "\n" for t in texts_c), encoding="utf-8")
    off_b = evaluate(texts_b, "final", "final_B")
    off_c = evaluate(texts_c, "final", "final_C", cat=3)
    bs = paired_bootstrap([c[j] for c, j in zip(counts, top1)], [c[j] for c, j in zip(counts, picks_c)],
                          [r["essay_id"] for r in rows], n_resamples=1000)
    return {"sentences": len(rows), "table": table, "official_B": off_b, "official_C": off_c,
            "bootstrap_C_vs_B": bs, "sentences_changed_C": sum(p[j]["gen_source"] != "original"
                                                                for p, j in zip(pools, picks_c))}


def write_markdown(res: dict, path: Path) -> None:
    s, p = res["sentence"], res["paragraph"]
    L = [f"# Kết quả FINAL — nhánh tiếng Anh", "",
         f"Chạy lúc {res['ran_at']}. Cấu hình khóa từ TUNE: `{json.dumps(res['config'], ensure_ascii=False)}`", "",
         f"## Mức câu (W&I+LOCNESS dev, phần FINAL: {s['sentences']} câu)", "",
         "| Cấu hình | TP | FP | FN | P | R | F0.5 |", "|---|---|---|---|---|---|---|"]
    for t in s["table"]:
        L.append(f"| {t['label'].strip()} | {t['TP']} | {t['FP']} | {t['FN']} | {t['P']:.4f} | {t['R']:.4f} | {t['F0.5']:.4f} |")
    ob, oc = s["official_B"]["correction"], s["official_C"]["correction"]
    bs = s["bootstrap_C_vs_B"]
    L += ["", f"Chấm chính thức (errant_compare): B F0.5 = {ob['F0.5']:.4f}, C F0.5 = {oc['F0.5']:.4f}  ",
          f"Phát hiện (span): B dF0.5 = {s['official_B']['detection']['F0.5']:.4f}, "
          f"C dF0.5 = {s['official_C']['detection']['F0.5']:.4f}  ",
          f"Bootstrap 95% theo bài: C − B = {bs['diff']:+.4f} [{bs['diff_lo']:+.4f}, {bs['diff_hi']:+.4f}], "
          f"p(C ≤ B) = {bs['p_B_not_better']}", "",
          f"## Mức đoạn (phần FINAL: {p['paragraphs']} đoạn)", "",
          "| | TP | FP | FN | P | R | F0.5 | dF0.5 | Đoạn bị sửa | Đoạn sạch bị sửa |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in p["results"].items():
        c, d = r["correction"], r["detection"]
        L.append(f"| {name} | {c['TP']} | {c['FP']} | {c['FN']} | {c['P']:.4f} | {c['R']:.4f} | {c['F0.5']:.4f} | "
                 f"{d['F0.5']:.4f} | {r['paragraphs_changed']}/{p['paragraphs']} | "
                 f"{r['clean_paragraphs_changed']}/{r['clean_paragraphs']} |")
    pb = p["bootstrap_C_vs_B"]
    L += ["", f"Sanity gold vs gold: {p['gold_sanity']['F0.5']:.4f}. Bất biến tách–ghép: "
              f"{'đạt' if not p['invariant_failures'] else 'LỖI'}, run A = văn bản gốc {p['A_identical']}/{p['paragraphs']}.  ",
          f"Bootstrap 95% theo bài: C − B = {pb['diff']:+.4f} [{pb['diff_lo']:+.4f}, {pb['diff_hi']:+.4f}], "
          f"p(C ≤ B) = {pb['p_B_not_better']}", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Chạy FINAL một lần với cấu hình đã khóa")
    ap.add_argument("--config", type=Path, default=SEL_DIR / "run_c.tune.manifest.json")
    ap.add_argument("--force", action="store_true", help="chạy lại dù đã có kết quả FINAL (phải ghi lý do trong report)")
    args = ap.parse_args(argv)

    out_json = FINAL_DIR / "results.json"
    if out_json.exists() and not args.force:
        raise SystemExit(f"FINAL đã chạy ({out_json}). Plan I.8: chỉ chạy một lần. Dùng --force nếu thật sự cần.")
    sent_c, para_c = CAND_DIR / "t5.final.jsonl", CAND_DIR / "t5_para.final.jsonl"
    for p in (args.config, sent_c, para_c):
        if not p.exists():
            raise SystemExit(f"thiếu {p}")
    check_pll(sent_c)
    check_pll(para_c)
    manifest = json.loads(args.config.read_text(encoding="utf-8"))
    config_hash = hashlib.sha256(json.dumps(manifest["chosen"], sort_keys=True).encode()).hexdigest()[:12]

    print("⚠️  Chạy FINAL — một lần duy nhất với cấu hình đã khóa.")
    print("[1/2] Mức câu ...")
    sent = sentence_level(sent_c, manifest)
    print("[2/2] Mức đoạn ...")
    para = paragraph_pipeline.assemble("final", para_c, args.config)

    res = {"ran_at": dt.datetime.now().isoformat(timespec="seconds"), "forced": args.force,
           "config": manifest["chosen"], "config_sha256_12": config_hash,
           "sentence": sent, "paragraph": para}
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    write_markdown(res, FINAL_DIR / "RESULTS.md")
    print((FINAL_DIR / "RESULTS.md").read_text(encoding="utf-8"))
    print(f"Đã ghi {out_json} và runs/en/final/RESULTS.md")


if __name__ == "__main__":
    main()
