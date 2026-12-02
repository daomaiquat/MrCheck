import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.jsonl import write_jsonl
from common.schema import ParagraphRecord
from common.sentence_splitter import split_sentences
from en.data.paragraph_builder import ParagraphBuilder


def build(input_dir: Path, output_dir: Path, annotator_id: int):
    builder = ParagraphBuilder()
    output_dir.mkdir(parents=True, exist_ok=True)

    paragraphs_by_split = {"tune": [], "final": []}
    references_by_split = {"tune": [], "final": []}
    stats = {"files": [], "tune": {}, "final": {}}

    files = sorted(input_dir.glob("*.json"))

    for path in files:
        if path.name.endswith(".train.json"):
            split = "tune"
        elif path.name.endswith(".dev.json"):
            split = "final"
        else:
            continue

        dataset = builder.build_dataset([path], annotator_id)

        file_stats = dataset["file_stats"][0]
        stats["files"].append(file_stats)

        for item in dataset["paragraphs"]:
            if item["excluded"] or not item["alignment"]["matched"]:
                continue

            source = item["source"]
            gold = item["gold"]
            spans = split_sentences(source)

            para_id = (
                f"{path.stem}:{item['essay_id']}:"
                f"{item['paragraph_index']}"
            )

            record = ParagraphRecord(
                para_id=para_id,
                lang="en",
                text=source,
                split=split,
                origin=f"wi+locness:{path.stem}",
                sent_spans=spans,
            )

            paragraphs_by_split[split].append(record)

            references_by_split[split].append({
                "para_id": para_id,
                "gold": gold,
                "source_file": path.name,
                "essay_id": item["essay_id"],
                "paragraph_index": item["paragraph_index"],
                "cefr": item["cefr"],
            })

    for split in ("tune", "final"):
        paragraph_path = output_dir / f"{split}.paragraphs.jsonl"
        reference_path = output_dir / f"{split}.references.jsonl"

        write_jsonl(paragraphs_by_split[split], paragraph_path)

        with reference_path.open("w", encoding="utf-8") as file:
            for record in references_by_split[split]:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

        stats[split] = {
            "paragraphs": len(paragraphs_by_split[split]),
            "references": len(references_by_split[split]),
        }

    with (output_dir / "build_stats.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(stats, file, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "data_english_tham khảo" / "wi+locness" / "json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "en",
    )
    parser.add_argument("--annotator-id", type=int, default=0)

    args = parser.parse_args()

    build(args.input_dir, args.output_dir, args.annotator_id)


if __name__ == "__main__":
    main()