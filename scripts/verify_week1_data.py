"""Validate frozen data hashes, counts, article separation, and hold-out isolation."""
import argparse
from collections import Counter
from pathlib import Path
import json
from common.manifest import file_sha256, write_json
from vi.data import read_paragraphs_jsonl


def verify(root):
    root = Path(root)
    lock = json.loads((root / "split_lock.json").read_text(encoding="utf-8"))
    for name, expected in lock["files_sha256"].items():
        if file_sha256(root / name) != expected:
            raise ValueError(f"Hash mismatch: {name}")
    groups = [set(a) for a in lock["wiki_articles_by_split"].values()]
    for i, a in enumerate(groups):
        if any(a & b for b in groups[i + 1:]):
            raise ValueError("Wikipedia article leakage between splits")
    counts = {}
    seen = set()
    for split in ("train", "tune", "final"):
        records = read_paragraphs_jsonl(root / f"paragraphs_{split}.jsonl")
        counts[split] = dict(Counter(r.origin for r in records))
        if counts[split] != lock["counts_by_split"][split]:
            raise ValueError(f"Count mismatch in {split}")
        for record in records:
            if record.para_id in seen:
                raise ValueError(f"Duplicate para_id: {record.para_id}")
            seen.add(record.para_id)
            if record.split != split:
                raise ValueError("Split field does not match file")
            if split != "train":
                record.validate_exchange()
            if split != "final" and any(s.template in {"G4", "G5"} for s in record.noise_slots):
                raise ValueError("Hold-out grammar leakage")
    return {"hashes_valid": True, "article_disjoint": True, "holdout_isolated": True,
            "unique_para_ids": len(seen), "counts": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", default="runs/vi/week1_data_validation/report.json")
    args = parser.parse_args()
    result = verify(args.data_dir)
    write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False))
