import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.constraints import CandidateFeatures, ConstraintConfig
from common.jsonl import read_jsonl
from common.paragraph_merger import merge_paragraph
from common.run_template import RunConfig, run_paragraph
from common.schema import CandidateRecord, ParagraphRecord, SelectionItem, SelectionRecord
from common.scoring import ScoringConfig
from common.selection import SelectionConfig
from en.evaluation.errant_wrapper import ERRANTScorer
from scripts.run_selection import build_features
from en.ner_extractor import NERExtractor
from en.embedding_model import EmbeddingModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["tune", "final"], default="tune")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "en" / "processed")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "en" / "baseline")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "en" / "baseline")
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0],
    )
    args = parser.parse_args()

    paragraphs = read_jsonl(
        args.data_dir / f"{args.split}.paragraphs.jsonl",
        ParagraphRecord,
    )[:args.limit]

    candidates = read_jsonl(
        args.run_dir / f"{args.split}.scored_candidates.jsonl",
        CandidateRecord,
    )

    references = {}
    with (args.data_dir / f"{args.split}.references.jsonl").open(
        encoding="utf-8"
    ) as file:
        for line in file:
            item = json.loads(line)
            references[item["para_id"]] = item["gold"]

    candidates_by_paragraph = defaultdict(list)
    for candidate in candidates:
        candidates_by_paragraph[candidate.para_id].append(candidate)

    ner = NERExtractor()
    embedding = EmbeddingModel()
    scorer = ERRANTScorer()

    results = []

    for tau in args.thresholds:
        totals = {"tp": 0, "fp": 0, "fn": 0}
        changed = 0
        evaluated = 0

        for paragraph in paragraphs:
            records = candidates_by_paragraph.get(paragraph.para_id, [])
            if not records:
                continue

            original_by_sent = {
                record.sent_id: record
                for record in records
                if record.gen_source == "original"
            }

            filtered_records = []
            for record in records:
                if record.gen_source == "original":
                    filtered_records.append(record)
                    continue

                original = original_by_sent.get(record.sent_id)
                if original is None:
                    continue

                if (
                    record.logp_tok is not None
                    and original.logp_tok is not None
                    and record.logp_tok - original.logp_tok >= tau
                ):
                    filtered_records.append(record)

            features = build_features(filtered_records, ner, embedding)

            config = RunConfig(
                constraints=ConstraintConfig(
                    preserve_entities=True,
                    preserve_numbers=True,
                ),
                scoring=ScoringConfig(logp_weight=1.0, pll_weight=0.0),
                selection=SelectionConfig(
                    transition_weight=0.0,
                    change_budget=None,
                ),
            )

            result = run_paragraph(
                paragraph=paragraph,
                candidates=filtered_records,
                features=features,
                config=config,
            )

            selections = [
                SelectionItem(
                    sent_id=sent_id,
                    chosen=record.candidate_text,
                    reason=(
                        "kept_original"
                        if record.gen_source == "original"
                        else f"selected_{record.gen_source}"
                    ),
                    n_filtered=result.filtered_counts.get(sent_id, 0),
                )
                for sent_id, record in sorted(result.selection.selected.items())
            ]

            selection = SelectionRecord(
                para_id=paragraph.para_id,
                selections=selections,
            )
            prediction = merge_paragraph(paragraph, selection)

            source_sentences = [
                paragraph.text[start:end]
                for start, end in paragraph.sent_spans
            ]
            from common.sentence_splitter import split_sentences

            pred_spans = split_sentences(prediction)
            gold_spans = split_sentences(references[paragraph.para_id])

            if not (
                len(source_sentences) == len(pred_spans) == len(gold_spans)
            ):
                continue

            for source, pred_span, gold_span in zip(
                source_sentences, pred_spans, gold_spans
            ):
                pred = prediction[pred_span[0]:pred_span[1]]
                gold = references[paragraph.para_id][gold_span[0]:gold_span[1]]
                score = scorer.score_sentence(source, pred, gold)

                for key in totals:
                    totals[key] += score[key]

            changed += result.selection.changed_count
            evaluated += 1

        tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        denominator = 0.25 * precision + recall
        f05 = 1.25 * precision * recall / denominator if denominator else 0

        results.append({
            "tau": tau,
            "paragraphs": evaluated,
            "changed_sentences": changed,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f0.5": f05,
        })

        print(
            f"tau={tau:.2f} | changed={changed} | "
            f"P={precision:.4f} R={recall:.4f} F0.5={f05:.4f}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{args.split}.threshold_results.json"
    output_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
