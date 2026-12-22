"""Prepare the locked data for the Vietnamese spelling detector and evaluation."""

from __future__ import annotations

import argparse
import json
import platform
import re
from collections import Counter
from pathlib import Path

from common.manifest import file_sha256, write_json
from vi.data import normalize_nfc
from vi.data.tokenization import tokenize
from vi.data.spelling_pairs import EXCLUDED_TRAIN_PAIR, wiki_overlap_dev_ids
from vi.data.spelling_confusions import build_confusion_table
from vi.data.wiki_noise import CleanArticleParagraph, split_by_article
from vi.spelling_e2e.edit_ops import apply_edits
from vi.spelling_e2e.gold_alignment import align_edits, detector_labels, edit_record, pair_edits

DATA = Path("data/vi")
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path("runs/vi/spelling_e2e/step2_data")
SPLITS = ("train", "dev", "select")
WIKI_ORIGINS = {"wiki_clean", "wiki_spell_A", "wiki_spell_B", "wiki_spell_C"}
WIKI_RATIOS = {"calibration": 0.5, "comparison": 0.5}
KINDS = ("replace", "insert", "delete", "join", "split", "spacing")
PROTOCOL = {
    "train": "Labeled train only for updating weights and building generator resources.",
    "dev": "Select checkpoints on dev after Wiki target overlap filtering.",
    "select": {
        "scorer": "vi.evaluation.slot_metrics.VsecScorer",
        "punct_mode": "keep",
        "metrics": ["tp", "fp", "fn", "precision", "recall", "f1", "f0.5", "exact"],
        "exact": "Token equality to primary target, as in VsecScorer. Report multi-reference oracle separately.",
        "go_no_go": {"min_precision": 0.75, "min_recall": 0.30},
        "usage": "Calibrate correction thresholds and make the go/no-go decision.",
    },
    "detector": {
        "punct_mode": "split",
        "span_labels": ["O", "B", "I"],
        "gap_labels": [0, 1],
        "span_match": "Exact start/end of each BIO span in original text.",
        "gap_match": "A predicted offset in the inclusive gap interval. Count each gap at most once.",
        "whitespace_only": "Preserve spacing edits in gold, with no positive detector label.",
        "metrics": ["span_recall", "gap_recall", "opened_positions_per_sentence"],
    },
    "wiki_tune": {
        "usage": "Use calibration for thresholds and comparison for system comparisons grouped by source article.",
        "metrics": ["clean_paragraphs_changed", "copy_oracle_coverage", "p50", "p95"],
        "clean_change": "A change to the verbatim input paragraph.",
    },
    "word_probe": "VGEC decision only. Report by subgroup, without tuning or document-level claims.",
    "final": "Verify checksums only during preparation. Evaluate once after the configuration is frozen.",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def check_hash(path: Path, expected: str) -> str:
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    return actual


def checked_inputs(data: Path) -> tuple[dict, dict[str, list[dict]], dict[str, str]]:
    benchmarks = data / "benchmarks"
    lock_path = benchmarks / "split_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    spelling = data / "training" / "spelling_model"
    readme = spelling / "README.md"
    published = {
        split: (int(count.replace(".", "")), sha)
        for split, count, sha in re.findall(
            r"\| `(train|dev|select)\.jsonl` \| ([\d.]+) \| `([a-f0-9]{64})`",
            readme.read_text(encoding="utf-8"),
        )
    }
    hashes = {str(lock_path): file_sha256(lock_path), str(readme): file_sha256(readme)}
    for filename, sha in lock["files_sha256"].items():
        path = benchmarks / filename
        hashes[str(path)] = check_hash(path, sha)
    splits = {}
    all_ids = set()
    for split in SPLITS:
        count, sha = published[split]
        path = spelling / f"{split}.jsonl"
        hashes[str(path)] = check_hash(path, sha)
        rows = read_jsonl(path)
        ids = {(row["para_id"], row["sent_idx"]) for row in rows}
        if len(rows) != count or len(ids) != count or ids & all_ids:
            raise ValueError(f"Unexpected row count or repeated ID in {path}")
        all_ids.update(ids)
        splits[split] = rows
    return lock, splits, hashes


def inference_row(row: dict) -> dict:
    identity = {"sent_idx": row["sent_idx"]} if "sent_idx" in row else {}
    return {"para_id": row["para_id"], **identity, "text": row["text"]}


def prepare_pairs(rows: list[dict], exclusions: dict[tuple, str]) -> tuple[dict, dict]:
    records = {"inputs": [], "detector": [], "gold": []}
    failures, ambiguous_rows, excluded_rows = [], [], []
    by_source = Counter()
    edit_counts = Counter(dict.fromkeys(KINDS, 0))
    span_counts = edit_counts.copy()
    gap_counts = edit_counts.copy()
    clean = spans = gaps = positive_spans = positive_gaps = 0
    alternative_slots = empty_alternative_slots = 0
    for row in rows:
        key = (row["para_id"], row["sent_idx"])
        identity = {"para_id": key[0], "sent_idx": key[1]}
        if key in exclusions:
            excluded_rows.append({**identity, "source": row["source"], "reason": exclusions[key]})
            continue
        text = row["text"]
        try:
            edits, aligned_slots, ambiguous = pair_edits(row)
            if apply_edits(text, edits) != row["target"]:
                raise ValueError("Aligned edits do not reconstruct target")
        except ValueError as exc:
            failures.append({**identity, "source": row["source"], "reason": str(exc)})
            continue
        labels, span_kinds, gap_kinds = detector_labels(text, edits)
        candidate = inference_row(row)
        records["inputs"].append(candidate)
        records["detector"].append({**candidate, **labels})
        serialized_edits = [edit_record(edit) for edit in edits]
        records["gold"].append({
            **row, "edits": serialized_edits,
            "aligned_slots": aligned_slots, "alignment_ambiguous": ambiguous,
        })
        if ambiguous:
            ambiguous_rows.append({**identity, "source": row["source"]})
        for slot in row.get("noise_slots") or []:
            alternatives = slot.get("gold_alts") or []
            alternative_slots += bool(alternatives)
            empty_alternative_slots += "" in alternatives
        by_source[row["source"]] += 1
        clean += not edits
        spans += len(labels["span_labels"])
        gaps += len(labels["gap_labels"])
        positive_spans += sum(label != "O" for label in labels["span_labels"])
        positive_gaps += sum(labels["gap_labels"])
        edit_counts.update(edit["kind"] for edit in serialized_edits)
        span_counts.update({kind: len(ids) for kind, ids in span_kinds.items()})
        gap_counts.update({kind: len(ids) for kind, ids in gap_kinds.items()})

    kept = len(records["inputs"])
    return records, {
        "original_rows": len(rows), "original_clean": sum(row["text"] == row["target"] for row in rows),
        "used_rows": kept, "clean": clean, "with_errors": kept - clean, "by_source": dict(by_source),
        "gold_slots": sum(len(row.get("noise_slots") or []) for row in records["gold"]),
        "gold_slots_with_alternatives": alternative_slots,
        "gold_slots_with_empty_alternative": empty_alternative_slots,
        "edits_by_kind": dict(edit_counts), "positive_token_labels_by_kind": dict(span_counts),
        "positive_gap_labels_by_kind": dict(gap_counts),
        "token_labels": {"total": spans, "positive": positive_spans},
        "gap_labels": {"total": gaps, "positive": positive_gaps},
        "ambiguous_rows_count": len(ambiguous_rows), "ambiguous_rows": ambiguous_rows,
        "excluded_rows": excluded_rows, "reconstruction_failures": failures,
    }


def wiki_partitions(rows: list[dict], lock: dict) -> tuple[dict, dict]:
    wiki = [row for row in rows if row["origin"] in WIKI_ORIGINS]
    article = {row["para_id"]: row["para_id"].split("_tune_", 1)[0] for row in wiki}
    if set(article.values()) != set(lock["wiki_articles_by_split"]["tune"]):
        raise ValueError("Wiki TUNE article IDs differ from split lock")
    # Balance using the clean variants, then assign every variant with its source article.
    clean = [
        CleanArticleParagraph(article[row["para_id"]], "", row["text"])
        for row in wiki if row["origin"] == "wiki_clean"
    ]
    split = split_by_article(clean, WIKI_RATIOS, seed=lock["seed"])
    parts, summary = {}, {}
    for side, clean_paragraphs in split.items():
        articles = {paragraph.article_id for paragraph in clean_paragraphs}
        selected = [
            {**row, "article_id": article[row["para_id"]]}
            for row in wiki if article[row["para_id"]] in articles
        ]
        parts[side] = selected
        summary[side] = {
            "article_ids": sorted(articles),
            "origins": dict(Counter(row["origin"] for row in selected)),
        }
    return parts, summary


def word_probe(rows: list[dict]) -> tuple[list[dict], dict]:
    selected = []
    for row in rows:
        if row["label"] == 0:
            selected.append({**row, "subgroup": "clean_control"})
        elif row["label_name"] == "redundant_function_word":
            selected.append({**row, "subgroup": "annotated_redundant_function_word"})
        else:
            matching_refs = []
            for i, reference in enumerate(row["references"]):
                edits, ambiguous = align_edits(row["text"], reference)
                if edits and not ambiguous and all(
                    not edit.before.strip() and edit.replacement.strip()
                    and all(word.isalpha() for word in tokenize(edit.replacement, "split"))
                    for edit in edits
                ):
                    matching_refs.append(i)
            if matching_refs:
                selected.append({
                    **row, "subgroup": "possible_missing_word", "insertion_reference_indices": matching_refs,
                })
    return selected, {
        "source": "vgec_probe_decision.jsonl", "context": "Sentence only",
        "document_ids_available": False,
        "origins": dict(Counter(row["subgroup"] for row in selected)),
    }


def prepare(data: Path, output: Path) -> dict:
    if output.resolve().is_relative_to(data.resolve().parent):
        raise ValueError("The output directory must be outside the source data directory")
    lock, rows, hashes = checked_inputs(data)
    dev_exclusions = {
        key: "wiki_target_in_train" for key in wiki_overlap_dev_ids(rows["train"], rows["dev"])
    }
    exclusions = {
        "train": {EXCLUDED_TRAIN_PAIR: "known_misaligned_vilexnorm_pair"},
        "dev": dev_exclusions,
        "select": {},
    }
    files, ids, split_stats = {}, {}, {}
    for split in SPLITS:
        records, split_stats[split] = prepare_pairs(rows[split], exclusions[split])
        for kind, values in records.items():
            files[f"{split}.{kind}.jsonl"] = values
        ids[split] = [[row["para_id"], row["sent_idx"]] for row in records["inputs"]]

    benchmarks = data / "benchmarks"
    wiki, wiki_stats = wiki_partitions(read_jsonl(benchmarks / "paragraphs_tune.jsonl"), lock)
    probe, probe_stats = word_probe(read_jsonl(benchmarks / "vgec_probe_decision.jsonl"))
    for name, values in {
        **{f"wiki_{side}": records for side, records in wiki.items()},
        "word_probe": probe,
    }.items():
        files[f"{name}.inputs.jsonl"] = [inference_row(row) for row in values]
        files[f"{name}.gold.jsonl"] = values
        ids[name] = [row["para_id"] for row in values]

    train = files["train.gold.jsonl"]
    confusion = build_confusion_table(train)
    lexicon = Counter(
        token.casefold() for row in train for token in tokenize(normalize_nfc(row["target"]), "split")
        if token.isalpha()
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, values in files.items():
        write_jsonl(output / name, values)
    write_json(output / "ids.json", ids)
    write_json(output / "train_resources.json", {
        "confusion_correct_to_wrong": {key: dict(sorted(confusion[key].items())) for key in sorted(confusion)},
        "lexicon_target_counts": dict(sorted(lexicon.items())),
    })
    ready = all(not counts["reconstruction_failures"] for counts in split_stats.values())
    report = {
        "ready": ready, "splits": split_stats, "wiki_tune": wiki_stats, "word_probe": probe_stats,
        "train_resources": {"confusion_keys": len(confusion), "lexicon_entries": len(lexicon)},
    }
    write_json(output / "report.json", report)
    artifact_names = [*files, "ids.json", "train_resources.json", "report.json"]
    write_json(output / "manifest.json", {
        "run": output.name, "seed": lock["seed"], "python": platform.python_version(),
        "protocol": PROTOCOL, "wiki_tune_article_ratios": WIKI_RATIOS,
        "input_sha256": hashes,
        "code_sha256": {
            path: file_sha256(ROOT / path) for path in (
                "vi/spelling_e2e/prepare_data.py", "vi/spelling_e2e/gold_alignment.py",
                "vi/spelling_e2e/edit_ops.py", "vi/data/tokenization.py", "vi/data/spelling_pairs.py",
                "vi/data/wiki_noise.py", "vi/data/spelling_confusions.py", "vi/evaluation/slot_metrics.py",
            )
        },
        "output_sha256": {name: file_sha256(output / name) for name in artifact_names},
        "ready": ready,
    })
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = prepare(DATA, args.out_dir)
    if not report["ready"]:
        raise SystemExit(f"Some rows failed reconstruction. See {args.out_dir / 'report.json'}")
    print(f"Report: {args.out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
