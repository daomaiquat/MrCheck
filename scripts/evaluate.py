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
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed" / "en")
    args = parser.parse_args()

    paragraphs = read_jsonl(
        args.data_dir / f"{args.split}.paragraphs.jsonl",
        ParagraphRecord,
    )
    references = read_jsonl_dict(
        args.data_dir / f"{args.split}.references.jsonl"
    )
    predictions = read_jsonl_dict(
        args.data_dir / f"{args.split}.corrected.jsonl"
    )

    reference_map = {item["para_id"]: item["gold"] for item in references}
    prediction_map = {item["para_id"]: item["text"] for item in predictions}

    scorer = ERRANTScorer()
    totals = {"tp": 0, "fp": 0, "fn": 0}
    evaluated = 0
    missing_references = []
    missing_predictions = []

    for paragraph in paragraphs:
        para_id = paragraph.para_id

        if para_id not in reference_map:
            missing_references.append(para_id)
            continue

        prediction = prediction_map.get(para_id, "")

        if para_id not in prediction_map:
            missing_predictions.append(para_id)

        result = scorer.score_sentence(
            paragraph.text,
            prediction,
            reference_map[para_id],
        )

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
    print(f"Missing predictions: {len(missing_predictions)}")
    print(f"Missing references: {len(missing_references)}")
    print(f"TP: {tp} | FP: {fp} | FN: {fn}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F0.5: {f05:.4f}")

    if missing_predictions:
        print("First missing prediction IDs:", missing_predictions[:10])

    if missing_references:
        print("First missing reference IDs:", missing_references[:10])


if __name__ == "__main__":
    main()