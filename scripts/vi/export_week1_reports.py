"""Export compact Week-1 evidence for Git, preserving full reports locally.

Run after the diagnostics: python -m scripts.vi.export_week1_reports
Only per-observation details and long flagged-ID lists are omitted. Aggregates,
model/data provenance, the complete 20-sentence probe and source hashes remain.
"""
import argparse
import json
from pathlib import Path
from common.manifest import file_sha256, write_json


REPORTS = (
    ("week1_summary.json", "summary.json", ()),
    ("week1_jitter_sbert/report.json", "jitter_sbert.json", ("details",)),
    ("week1_jitter_fasttext/report.json", "jitter_fasttext.json", ("details",)),
    ("week1_overlap_all/report.json", "overlap_all.json", ("flagged_ids",)),
    ("week1_overlap_tune/report.json", "overlap_tune.json", ("flagged_ids",)),
    ("week1_probe/report.json", "probe.json", ()),
    ("week1_fasttext_parity/report.json", "fasttext_parity.json", ()),
    ("week1_data_validation/report.json", "data_validation.json", ()),
    ("week1_A_full_tune/summary.json", "run_A_full_tune.json", ()),
    ("week1_A_demo/summary.json", "run_A_demo.json", ()),
)
MANIFEST_RUNS = ("week1_probe", "week1_jitter_sbert", "week1_jitter_fasttext",
                 "week1_A_full_tune", "week1_A_demo", "week1_overlap_all", "week1_overlap_tune")


def export_reports(runs_dir, output_dir, legacy_report):
    runs_dir, output_dir = Path(runs_dir), Path(output_dir)
    sources = [(runs_dir / src, dest, omitted) for src, dest, omitted in REPORTS]
    sources += [(runs_dir / run / "manifest.json", f"manifests/{run}.json", ())
                for run in MANIFEST_RUNS]
    sources.append((Path(legacy_report), "legacy_overlap.json", ("flagged_ids",)))
    # Read every source before writing, so missing runs cannot produce a partial export.
    loaded = [(source, destination, omitted, json.loads(source.read_text(encoding="utf-8")))
              for source, destination, omitted in sources]
    index = {}
    for source, destination, omitted, full in loaded:
        compact = {key: value for key, value in full.items() if key not in omitted}
        write_json(output_dir / destination, compact)
        index[destination] = {"full_source": source.as_posix(),
                              "full_source_sha256": file_sha256(source),
                              "omitted_fields": list(omitted),
                              "export_sha256": file_sha256(output_dir / destination)}
    write_json(output_dir / "index.json", index)
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default="runs/vi")
    parser.add_argument("--output", default="reports/vi/week1")
    parser.add_argument("--legacy-report", default="data/vi/benchmarks/ngram_overlap_report.json")
    args = parser.parse_args()
    index = export_reports(args.runs_dir, args.output, args.legacy_report)
    print(f"Exported {len(index)} compact artifacts to {args.output}")
