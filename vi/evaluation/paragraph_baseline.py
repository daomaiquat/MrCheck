"""Run CPU paragraph baseline B independently for each saved candidate source.

TUNE only: this command neither changes an existing FINAL lock nor scores FINAL.
The run manifest is written before scoring; an existing run is never overwritten.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import json
import importlib.metadata
from pathlib import Path

from common.jsonl import read_jsonl, write_jsonl
from common.manifest import file_sha256, make_manifest, write_json
from common.schema import CandidateRecord, ParagraphRecord
from vi.pipeline import BaselineConfig, VietnamesePipeline


def _score(paragraphs, outputs):
    from vi.data.gector_tags import tokenize
    from vi.data.spelling_dataset import rebuild_clean_text
    from vi.evaluation.slot_metrics import VsecScorer
    records = [{**p.model_dump(), "target": rebuild_clean_text(p.text, p.model_dump()["noise_slots"])}
               for p in paragraphs]
    scores = VsecScorer(records).score([tokenize(text) for text in outputs])
    # VsecScorer's record unit is a sentence in its original use; here it is a
    # paragraph. Do not mislabel paragraph counts as sentence-level accuracy.
    scores["n_paragraphs"] = scores.pop("n_sentences")
    scores["n_changed_paragraphs"] = scores.pop("n_changed")
    scores["n_exact_paragraphs"] = scores.pop("n_exact")
    return scores


def _group_metrics(results):
    paragraphs = [r.paragraph for r in results]
    clean_paragraphs = [r for r in results if not r.paragraph.noise_slots]
    clean_sentences = changed_clean = 0
    for result in results:
        for item, (start, end) in zip(result.selection.selections, result.paragraph.sent_spans, strict=True):
            slots = result.paragraph.noise_slots
            if not any(s.pos[0] < end and s.pos[1] > start for s in slots):
                clean_sentences += 1
                changed_clean += item.chosen != result.paragraph.text[start:end]
    raw = sum(r.diagnostics["raw_rows"] for r in results)
    n_sentences = sum(len(p.sent_spans) for p in paragraphs)
    totals = Counter()
    rejections = Counter()
    for r in results:
        totals.update({k: v for k, v in r.diagnostics.items() if type(v) is int})
        rejections.update(r.diagnostics["rejections"])
    return {"paragraphs": len(results), "sentences": n_sentences,
        "correction": _score(paragraphs, [r.corrected_text for r in results]),
        "gold_slot_candidate_coverage": _gold_coverage(results),
        "raw_candidate_position_coverage": totals["raw_covered_positions"] / max(n_sentences, 1),
        "valid_candidate_position_coverage": totals["valid_covered_positions"] / max(n_sentences, 1),
        "raw_duplicate_rate": totals["raw_duplicate_rows"] / max(raw, 1),
        "totals": dict(totals), "rejections": dict(rejections),
        "clean_sentences": clean_sentences, "changed_clean_sentences": changed_clean,
        "clean_sentence_change_rate": changed_clean / max(clean_sentences, 1),
        "clean_paragraphs": len(clean_paragraphs),
        "changed_clean_paragraphs": sum(r.corrected_text != r.paragraph.text for r in clean_paragraphs)}


def _gold_coverage(results):
    """Union of correctly repairable annotated slots, before/after hard guards.

This is an oracle coverage diagnostic, not the score of an actual selection.
Each candidate is substituted at its own position with other sentences original.
"""
    from vi.data.gector_tags import tokenize
    from vi.evaluation.slot_metrics import _match_vsec_edits, vsec_slots
    before = after = total = 0
    for result in results:
        paragraph = result.paragraph
        slots = vsec_slots(paragraph.model_dump(), "keep")
        total += len(slots)
        if not slots:
            continue
        original = tokenize(paragraph.text)
        counts = []
        for pool in (result.candidate_pool, result.filtered_pool):
            matched = 0
            for sent_id, rows in pool.items():
                start, end = paragraph.sent_spans[sent_id]
                for row in rows:
                    if row.gen_source == "original":
                        continue
                    text = paragraph.text[:start] + row.candidate_text + paragraph.text[end:]
                    matched |= _match_vsec_edits(original, tokenize(text), slots)[3]
            counts.append(matched.bit_count())
        before += counts[0]
        after += counts[1]
    return {"gold_slots": total, "covered_before_multiset": before,
            "covered_after_multiset": after, "recall_before_multiset": before / max(total, 1),
            "recall_after_multiset": after / max(total, 1),
            "note": "Union over structurally valid candidates, not a realizable joint oracle selection."}


def run_baseline(paragraphs_path, candidates_path, output_dir, *, sources=None,
                 config=None, generation_manifest=None, seed=42):
    paragraphs = read_jsonl(paragraphs_path, ParagraphRecord)
    candidates = read_jsonl(candidates_path, CandidateRecord)
    if not paragraphs or any(p.split != "tune" for p in paragraphs):
        raise ValueError("This integration run accepts non-empty TUNE input only")
    all_sources = sorted({c.gen_source for c in candidates} - {"original"})
    config = config or BaselineConfig()
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a fresh run directory: {out}")
    provenance = None
    inputs = [paragraphs_path, candidates_path]
    if generation_manifest:
        provenance = json.loads(Path(generation_manifest).read_text(encoding="utf-8"))
        # Bind supplied provenance to the exact input artifacts, not just its filename.
        hashes = provenance.get("files_sha256", {})
        for name, path in (("paragraphs.jsonl", paragraphs_path), ("candidates.jsonl", candidates_path)):
            if hashes.get(name) != file_sha256(path):
                raise ValueError(f"Generation provenance hash mismatch: {name}")
        inputs.append(generation_manifest)
    if provenance is None:
        raise ValueError("A generation manifest with input/candidate hashes is required")
    advertised = provenance.get("config", {}).get("gen_source") or provenance.get("source", {}).get("gen_source")
    known_sources = set(all_sources) | ({advertised} if advertised else set())
    sources = sources or all_sources or ([advertised] if advertised else [])
    if not sources or len(set(sources)) != len(sources) or "original" in sources:
        raise ValueError("Specify at least one unique generated source")
    if any(source not in known_sources for source in sources):
        raise ValueError("Requested source has neither raw rows nor generation provenance")
    out.mkdir(parents=True, exist_ok=True)
    manifest = make_manifest(run="vi_paragraph_B_TUNE", seed=seed, inputs=inputs,
        config={"sources": sources, "baseline": asdict(config), "selection": "min_valid_beam_rank",
                "split": "tune", "para_ids": [p.para_id for p in paragraphs],
                "scores": "unused", "final_status": "not_authorized_by_this_run"})
    manifest["generation_provenance"] = provenance
    manifest["libraries"]["pydantic"] = importlib.metadata.version("pydantic")
    manifest["status"] = "prepared_before_scoring"
    write_json(out / "manifest.json", manifest)
    reports = {}
    pipeline = VietnamesePipeline(config)
    for source_index, source in enumerate(sources):
        results = pipeline.process_files(paragraphs_path, candidates_path, source=source)
        # Numbered directories avoid source IDs being interpreted as filesystem paths.
        directory = out / f"source_{source_index:02d}"
        write_jsonl([r.selection for r in results], directory / "selection.jsonl")
        (directory / "paragraphs_corrected.jsonl").write_text("".join(
            json.dumps({"para_id": r.paragraph.para_id, "text": r.corrected_text}, ensure_ascii=False) + "\n"
            for r in results), encoding="utf-8", newline="\n")
        report = {"source": source, "configuration": asdict(config),
                  "overall": _group_metrics(results),
                  "by_origin": {origin: _group_metrics([r for r in results if r.paragraph.origin == origin])
                                for origin in sorted({p.origin for p in paragraphs})}}
        reports[source] = report
        write_json(directory / "report.json", report)
        write_json(directory / "diagnostics.json", {r.paragraph.para_id: r.diagnostics for r in results})
    # Across-source overlap uses raw rows and positions, before merging any pool.
    by_text = {}
    for row in candidates:
        if row.gen_source in sources:
            key = (row.para_id, row.sent_id, row.candidate_text)
            by_text.setdefault(key, set()).add(row.gen_source)
    report = {"split": "tune", "para_ids": [p.para_id for p in paragraphs], "sources": reports,
              "raw_cross_source_shared_texts": sum(len(s) > 1 for s in by_text.values()),
              "metric_notes": ["Coverage means a candidate row exists at a sentence position, not gold recall.",
                 "Gold-slot candidate coverage is separately reported before/after multiset guards.",
                 "Duplicate counts use raw source rows before pool deduplication.",
                 "Correction P/R/F1 use the repository VsecScorer and all slot references.",
                 "No PLL, margin or cross-sentence ranking is applied in Run B."]}
    write_json(out / "report.json", report)
    headers = ["| Source | Config | Paragraphs | Correction P | R | F1 | Raw coverage | Valid coverage | Duplicates | Clean sentences changed |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for source, row in reports.items():
        m = row["overall"]
        score = m["correction"]
        label = "entity+number guards" if config.preserve_entities and config.preserve_numbers else "ablation"
        headers.append(f"| {source} | {label} | {m['paragraphs']} | {score['precision']:.4f} | {score['recall']:.4f} | {score['f1']:.4f} | {m['raw_candidate_position_coverage']:.4f} | {m['valid_candidate_position_coverage']:.4f} | {m['raw_duplicate_rate']:.4f} | {m['changed_clean_sentences']}/{m['clean_sentences']} |")
    (out / "table.md").write_text("\n".join(headers) + "\n", encoding="utf-8", newline="\n")
    manifest["status"] = "TUNE_completed_no_FINAL_scored"
    manifest["outputs_sha256"] = {p.relative_to(out).as_posix(): file_sha256(p)
                                    for p in out.rglob("*") if p.is_file() and p.name != "manifest.json"}
    write_json(out / "manifest.json", manifest)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paragraphs", required=True)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--generation-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", action="append")
    args = parser.parse_args()
    result = run_baseline(args.paragraphs, args.candidates, args.output,
        sources=args.source, generation_manifest=args.generation_manifest)
    print(json.dumps({s: row["overall"] for s, row in result["sources"].items()}, ensure_ascii=False))
