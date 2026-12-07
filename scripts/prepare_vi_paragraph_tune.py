"""Freeze a common deterministic Wikipedia TUNE list before candidate generation.

Default is a 20-paragraph CPU smoke (four paragraphs per available origin), not
the full TUNE benchmark. Use --per-origin 0 to retain every eligible paragraph.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

from common.jsonl import read_jsonl, write_jsonl
from common.manifest import file_sha256, write_json
from common.schema import ParagraphRecord


def prepare(input_path, output, per_origin=4, seed=42):
    if per_origin < 0:
        raise ValueError("per_origin must be non-negative")
    records = read_jsonl(input_path, ParagraphRecord)
    if len({r.para_id for r in records}) != len(records):
        raise ValueError("Duplicate paragraph IDs")
    eligible = [r for r in records if r.split == "tune" and r.lang == "vi" and r.origin.startswith("wiki_")]
    by_origin = defaultdict(list)
    for record in eligible:
        by_origin[record.origin].append(record)
    chosen = []
    for origin in sorted(by_origin):
        rows = sorted(by_origin[origin], key=lambda r: hashlib.sha256(f"{seed}:{r.para_id}".encode()).digest())
        chosen.extend(rows[:per_origin] if per_origin else rows)
    chosen.sort(key=lambda r: r.para_id)
    if not chosen:
        raise ValueError("No eligible Wikipedia TUNE paragraphs")
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Refuse to overwrite an existing TUNE list")
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(chosen, out / "paragraphs.jsonl")
    report = {"purpose": "CPU_integration_smoke" if per_origin else "full_Wikipedia_TUNE",
        "seed": seed, "split": "tune", "input_sha256": file_sha256(input_path),
        "paragraphs_sha256": file_sha256(out / "paragraphs.jsonl"),
        "eligible_paragraphs": len(eligible), "selected_paragraphs": len(chosen),
        "selected_sentences": sum(len(r.sent_spans) for r in chosen),
        "per_origin": dict(Counter(r.origin for r in chosen)),
        "para_ids": [r.para_id for r in chosen], "missing_ids": [],
        "selection": "SHA256(seed:para_id), per-origin prefix, fixed before inference"}
    write_json(out / "tune_list.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data_vi/paragraphs_tune.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-origin", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = prepare(args.input, args.output, args.per_origin, args.seed)
    print({k: v for k, v in result.items() if k != "para_ids"})
