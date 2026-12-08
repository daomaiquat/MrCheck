import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.jsonl import read_jsonl
from common.schema import CandidateRecord, ParagraphRecord
from common.sentence_splitter import split_sentences
from en.candidate_generators.t5_generator import T5Generator


def generate(
    split,
    input_dir,
    output_dir,
    num_beams,
    num_return_sequences,
    limit=None,
):
    input_path = input_dir / f"{split}.paragraphs.jsonl"
    output_path = output_dir / f"{split}.candidates.jsonl"

    paragraphs = read_jsonl(input_path, ParagraphRecord)

    if limit is not None:
        paragraphs = paragraphs[:limit]

    generator = T5Generator()
    generator.load_model()

    output_dir.mkdir(parents=True, exist_ok=True)
    total_records = 0

    with output_path.open("w", encoding="utf-8") as file:
        for index, paragraph in enumerate(paragraphs, start=1):
            spans = paragraph.sent_spans

            for sent_id, (start, end) in enumerate(spans):
                source = paragraph.text[start:end]

                records = [
                    CandidateRecord(
                        para_id=paragraph.para_id,
                        sent_id=sent_id,
                        source_text=source,
                        candidate_text=source,
                        gen_source="original",
                    )
                ]

                generated = generator.generate_records(
                    para_id=paragraph.para_id,
                    sent_id=sent_id,
                    text=source,
                    num_beams=num_beams,
                    num_return_sequences=num_return_sequences,
                )

                records.extend(generated)

                for record in records:
                    file.write(record.model_dump_json() + "\n")

                total_records += len(records)

            if index % 10 == 0 or index == len(paragraphs):
                file.flush()
                print(
                    f"[{split}] {index}/{len(paragraphs)} paragraphs "
                    f"| {total_records} candidates",
                    flush=True,
                )

    print(f"Saved: {output_path}")
    print(f"Total paragraphs: {len(paragraphs)}")
    print(f"Total candidate records: {total_records}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["tune", "final"],
        default="tune",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "data" / "en" / "processed",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "runs" / "en" / "baseline",
    )
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--num-return-sequences", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()

    if args.num_beams < 1:
        parser.error("--num-beams must be at least 1")

    if not 1 <= args.num_return_sequences <= args.num_beams:
        parser.error(
            "--num-return-sequences must be between 1 and --num-beams"
        )

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    generate(
        split=args.split,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        num_beams=args.num_beams,
        num_return_sequences=args.num_return_sequences,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
