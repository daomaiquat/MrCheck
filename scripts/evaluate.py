import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.jsonl import read_jsonl
from common.schema import ParagraphRecord
from common.sentence_splitter import split_sentences
from en.evaluation.errant_wrapper import ERRANTScorer


def read_jsonl_dict(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def get_sentences(text, spans=None):
    if spans is not None:
        return [text[start:end] for start, end in spans]
    return [text[start:end] for start, end in split_sentences(text)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["tune", "final"], default="tune")
    parser.add_argument("--data-dir", type=Path, help="Paragraphs and references (default: data/en/processed)")
    parser.add_argument(
        "--prediction-dir",
        type=Path,
        help="Corrected paragraphs (default: --data-dir when provided, else runs/en/baseline)",
    )
    args = parser.parse_args()
    data_dir = args.data_dir or ROOT / "data" / "en" / "processed"
    prediction_dir = args.prediction_dir or args.data_dir or ROOT / "runs" / "en" / "baseline"

    paragraphs = read_jsonl(
        data_dir / f"{args.split}.paragraphs.jsonl",
        ParagraphRecord,
    )
    references = read_jsonl_dict(
        data_dir / f"{args.split}.references.jsonl"
    )
    predictions = read_jsonl_dict(
        prediction_dir / f"{args.split}.corrected.jsonl"
    )

    reference_map = {item["para_id"]: item["gold"] for item in references}
    prediction_map = {item["para_id"]: item["text"] for item in predictions}

    scorer = ERRANTScorer()
    totals = {"tp": 0, "fp": 0, "fn": 0}
    evaluated = 0
    skipped = []

    for paragraph in paragraphs:
        para_id = paragraph.para_id

        if para_id not in prediction_map or para_id not in reference_map:
            continue

        source_sentences = get_sentences(paragraph.text, paragraph.sent_spans)
        prediction_sentences = get_sentences(prediction_map[para_id])
        reference_sentences = get_sentences(reference_map[para_id])

        if not (
            len(source_sentences)
            == len(prediction_sentences)
            == len(reference_sentences)
        ):
            skipped.append(para_id)
            continue

        for source, prediction, reference in zip(
            source_sentences,
            prediction_sentences,
            reference_sentences,
        ):
            result = scorer.score_sentence(source, prediction, reference)
            for key in totals:
                totals[key] += result[key]

        evaluated += 1

    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    denominator = 0.25 * precision + recall
    f05 = 1.25 * precision * recall / denominator if denominator else 0

    print(f"Split: {args.split}")
    print(f"Evaluated paragraphs: {evaluated}")
    print(f"Skipped paragraphs (sentence mismatch): {len(skipped)}")
    print(f"TP: {tp} | FP: {fp} | FN: {fn}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F0.5: {f05:.4f}")

    if skipped:
        print("First skipped IDs:", skipped[:10])


if __name__ == "__main__":
    main()
