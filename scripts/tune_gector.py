from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from en.evaluation.errant_eval import HEADER, evaluate, format_row 

DATA_DIR = ROOT / "runs" / "en" / "data"
GECTOR_DIR = ROOT / "outputs" / "evaluation" / "gector_en"
OUT_DIR = ROOT / "runs" / "en" / "gector"
LOCK = ROOT / "en" / "gector.locked.json"


def read_jsonl(path: Path):
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main():
    ap = argparse.ArgumentParser(description="Tune GECToR thresholds on TUNE and lock them")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if LOCK.exists() and not args.force:
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        sys.exit(f"{LOCK.name} already exists (chosen: {lock['chosen']}). Use --force only if TUNE outputs changed.")

    paras = [p for p in read_jsonl(DATA_DIR / "paragraphs.jsonl") if p["split"] == "tune"]
    files = sorted(GECTOR_DIR.glob("tune.kc*_me*.jsonl"))
    if not files:
        sys.exit(f"No tune.kc*_me*.jsonl in {GECTOR_DIR}. Run scripts/gector_en.py first.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"TUNE: {len(paras)} paragraphs, {len(files)} settings\n{HEADER}")
    for f in files:
        pred = {r["para_id"]: r["text"] for r in read_jsonl(f)}
        missing = sum(p["para_id"] not in pred for p in paras)
        if missing:
            sys.exit(f"{f.name}: {missing} TUNE paragraphs missing (was it run with --limit?).")
        hyp = [pred[p["para_id"]] for p in paras]
        setting = f.stem.split(".", 1)[1]                      
        res = evaluate(hyp, "tune", f"gector_{setting}", unit=".para", out_dir=OUT_DIR)
        c = res["correction"]
        rows.append({"setting": setting, "P": c["P"], "R": c["R"], "F0.5": c["F0.5"],
                     "changed": sum(h != p["text"] for h, p in zip(hyp, paras))})
        print(format_row(f"gector_{setting}", res) + f"   changed={rows[-1]['changed']}")

    best = max(rows, key=lambda r: (r["F0.5"], r["P"]))
    kc, me = (float(x[2:]) for x in best["setting"].split("_"))
    lock = {
        "locked_at": dt.datetime.now().isoformat(timespec="seconds"),
        "model": "gotutiyan/gector-roberta-base-5k",
        "chosen": {"keep_confidence": kc, "min_error_prob": me, "setting": best["setting"]},
        "tune_score": best,
        "grid": rows,
        "rule": "best paragraph-level F0.5 on TUNE (ties: higher P); FINAL scored once after locking",
        "final_file": f"outputs/evaluation/gector_en/final.{best['setting']}.jsonl",
    }
    LOCK.write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nChosen on TUNE: {best['setting']}  F0.5={best['F0.5']:.4f}  -> locked in {LOCK.relative_to(ROOT)}")
    print("Commit the lock, then score FINAL once:\n"
          f"  python scripts/score_systems.py --system gector={lock['final_file']}")


if __name__ == "__main__":
    main()
