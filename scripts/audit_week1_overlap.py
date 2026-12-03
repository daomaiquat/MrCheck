"""Stream reference corpora against an index of target Wikipedia n-grams.

Indexing only the target makes a full reference scan practical on an 8 GB PC.
This is an audit, not an instruction to silently change a locked split.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from common.manifest import make_manifest, write_json
from vi.data import read_paragraphs_jsonl
from vi.data.ngram_overlap import _normalize_for_ngram, _iter_ngram_hashes, _hash64


def audit(records, sources, ngram_size=8):
    inverse, exact = defaultdict(set), defaultdict(set)
    for record in records:
        tokens = _normalize_for_ngram(record.text)
        for gram in _iter_ngram_hashes(tokens, ngram_size):
            inverse[gram].add(record.para_id)
        for start, end in [*record.sent_spans, [0, len(record.text)]]:
            sent = _normalize_for_ngram(record.text[start:end])
            if len(sent) >= 6:
                exact[_hash64(" ".join(sent))].add(record.para_id)
    flagged, exact_ids, by_source = set(), set(), {}
    for path, keys in sources:
        hits, exact_hits = set(), set()
        count = texts = 0
        with Path(path).open(encoding="utf-8", newline="") as stream:
            rows = csv.DictReader(stream) if Path(path).suffix == ".csv" else (json.loads(line) for line in stream if line.strip())
            for row in rows:
                count += 1
                for key in keys:
                    text = row.get(key)
                    if not isinstance(text, str) or not text:
                        continue
                    texts += 1
                    tokens = _normalize_for_ngram(text)
                    matched = exact.get(_hash64(" ".join(tokens)), ())
                    exact_hits.update(matched)
                    hits.update(matched)
                    for gram in _iter_ngram_hashes(tokens, ngram_size):
                        hits.update(inverse.get(gram, ()))
        if not texts:
            raise ValueError(f"No reference text read from {path}; check field names {keys}")
        flagged.update(hits)
        exact_ids.update(exact_hits)
        by_source[str(path)] = {"rows": count, "texts": texts, "flagged": len(hits), "exact": len(exact_hits)}
    return {"ngram_size": ngram_size, "total_paragraphs": len(records),
            "flagged_paragraphs": len(flagged), "exact_match_paragraphs": len(exact_ids),
            "overlap_rate": len(flagged) / len(records) if records else 0,
            "checked_sources": by_source, "unchecked_sources": [], "flagged_ids": sorted(flagged),
            "action": "audit_only_do_not_rewrite_existing_lock"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--raw-dir", default="data_vi/raw")
    args = parser.parse_args()
    raw = Path(args.raw_dir)
    sources = [(raw / "bmd1905--error-correction-vi/vi_processed.csv", ["correct_text", "error_text"]),
               (raw / "nrl-ai--vn-spell-correction-train/train.jsonl", ["input", "target"]),
               (raw / "nrl-ai--vn-spell-correction-train/val.jsonl", ["input", "target"])]
    records = [r for r in read_paragraphs_jsonl(args.input) if r.origin == "wiki_clean"]
    if not records:
        raise ValueError("No wiki_clean paragraphs to audit")
    result = audit(records, sources)
    out = Path(args.output)
    write_json(out / "report.json", result)
    write_json(out / "manifest.json", make_manifest(
        run="ngram_overlap", seed=42, inputs=[args.input, *[p for p, _ in sources]],
        config={"ngram_size": 8, "min_sentence_tokens": 6, "reference_scan": "full"}))
    print(json.dumps({k: v for k, v in result.items() if k != "flagged_ids"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
