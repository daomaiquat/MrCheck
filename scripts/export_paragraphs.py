"""Export the TUNE/FINAL paragraph data (runs/en/data) in the JSONL format read by scripts/generate_candidates.py,
run_selection.py, tune_threshold.py, evaluate.py, finetune_t5_lora.py and generate_lora_sentences.py.

Input (from feat/en-selection, after `python -m en.data.paragraph_builder`):
    runs/en/data/paragraphs.jsonl       para_id, lang, text, split, origin, sent_spans, ...
    runs/en/data/paragraphs.gold.jsonl  para_id, gold_text, ...

Output (what scripts/generate_candidates.py, run_selection.py, tune_threshold.py, evaluate.py read):
    <out>/tune.paragraphs.jsonl   <out>/tune.references.jsonl
    <out>/final.paragraphs.jsonl  <out>/final.references.jsonl
    <out>/build_stats.json

Same essays, paragraphs, sentence spans and gold as runs A/B/C, so every system is scored on the same FINAL.

Usage:
    python scripts/export_paragraphs.py --data-dir runs/en/data --out data/processed/en
"""
import argparse
import json
from collections import Counter
from pathlib import Path

PARA_FIELDS = ("para_id", "lang", "text", "split", "origin", "sent_spans")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("runs/en/data"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/en"))
    args = ap.parse_args()

    paras = read_jsonl(args.data_dir / "paragraphs.jsonl")
    gold = {r["para_id"]: r["gold_text"] for r in read_jsonl(args.data_dir / "paragraphs.gold.jsonl")}

    args.out.mkdir(parents=True, exist_ok=True)
    files = {}
    for split in ("tune", "final"):
        files[split] = (
            (args.out / f"{split}.paragraphs.jsonl").open("w", encoding="utf-8"),
            (args.out / f"{split}.references.jsonl").open("w", encoding="utf-8"),
        )

    counts, sents, essays = Counter(), Counter(), {"tune": set(), "final": set()}
    for p in paras:
        pid, split = p["para_id"], p["split"]
        if pid not in gold:
            raise KeyError(f"no gold for {pid}")
        rec = {k: p[k] for k in PARA_FIELDS}
        rec["sent_spans"] = [list(s) for s in rec["sent_spans"]]
        ref = {
            "para_id": pid,
            "gold": gold[pid],
            "essay_id": pid.rsplit("-p", 1)[0],
            "source_file": p["origin"],
        }
        fp, fr = files[split]
        fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fr.write(json.dumps(ref, ensure_ascii=False) + "\n")
        counts[split] += 1
        sents[split] += len(rec["sent_spans"])
        essays[split].add(ref["essay_id"])

    for fp, fr in files.values():
        fp.close()
        fr.close()

    stats = {
        "source": str(args.data_dir),
        "split": "by essay, stratified A/B/C/N, tune_ratio=0.5, seed=13 (feat/en-selection)",
        **{s: {"paragraphs": counts[s], "sentences": sents[s], "essays": len(essays[s])} for s in ("tune", "final")},
    }
    (args.out / "build_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
