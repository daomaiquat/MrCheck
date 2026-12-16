import argparse
import json
import re
import sys
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.constraints import CandidateFeatures, ConstraintConfig
from common.jsonl import read_jsonl
from common.paragraph_merger import merge_paragraph
from common.run_template import RunConfig, run_paragraph
from common.schema import (
    CandidateRecord,
    ParagraphRecord,
    SelectionItem,
    SelectionRecord,
)
from common.scoring import ScoringConfig
from common.selection import SelectionConfig

from en.embedding_model import EmbeddingModel
from en.fluency_scorer import FluencyScorer
from en.ner_extractor import NERExtractor


def extract_numbers(text):
    matches = re.findall(
        r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)*(?:%|[A-Za-z]+)?",
        text,
    )

    normalized = []

    for match in matches:
        number_match = re.fullmatch(r"([\d.,]+)(.*)", match)
        number, suffix = number_match.groups()

        if "," in number and "." in number:
            number = number.replace(",", "")
        elif "," in number:
            decimal_part = number.rsplit(",", 1)[-1]
            number = (
                number.replace(",", "")
                if len(decimal_part) == 3
                else number.replace(",", ".")
            )
        elif "." in number:
            decimal_part = number.rsplit(".", 1)[-1]
            if len(decimal_part) == 3:
                number = number.replace(".", "")

        try:
            number = str(Decimal(number).normalize())
        except InvalidOperation:
            pass

        normalized.append(f"{number}{suffix.casefold()}")

    return tuple(normalized)


def build_features(records, ner, embedding):
    grouped = defaultdict(list)

    for record in records:
        grouped[record.sent_id].append(record)

    features = {}

    for sent_id, sentence_records in grouped.items():
        source = sentence_records[0].source_text

        source_entities = tuple(
            entity["text"] for entity in ner.extract(source)
        )
        source_numbers = extract_numbers(source)

        generated = [
            record
            for record in sentence_records
            if record.gen_source != "original"
        ]
        generated_texts = [
            record.candidate_text for record in generated
        ]

        similarities = embedding.similarities(
            source,
            generated_texts,
        )
        similarity_by_text = dict(zip(generated_texts, similarities))

        for record in sentence_records:
            candidate = record.candidate_text

            if record.gen_source == "original":
                similarity = 1.0
            else:
                similarity = similarity_by_text[candidate]

            candidate_entities = tuple(
                entity["text"]
                for entity in ner.extract(candidate)
            )

            features[(sent_id, candidate)] = CandidateFeatures(
                source_entities=source_entities,
                candidate_entities=candidate_entities,
                source_numbers=source_numbers,
                candidate_numbers=extract_numbers(candidate),
                similarity=similarity,
            )

    return features


def run(split, input_dir, output_dir, limit=None, tau=0.0):
    paragraphs = read_jsonl(
        input_dir / f"{split}.paragraphs.jsonl",
        ParagraphRecord,
    )
    candidates = read_jsonl(
        input_dir / f"{split}.candidates.jsonl",
        CandidateRecord,
    )

    if limit is not None:
        paragraphs = paragraphs[:limit]

    candidates_by_paragraph = defaultdict(list)

    for candidate in candidates:
        candidates_by_paragraph[candidate.para_id].append(candidate)

    scorer = FluencyScorer()
    ner = NERExtractor()
    embedding = EmbeddingModel()

    config = RunConfig(
        constraints=ConstraintConfig(
            preserve_entities=True,
            preserve_numbers=True,
        ),
        scoring=ScoringConfig(
            logp_weight=1.0,
            pll_weight=0.0,
        ),
        selection=SelectionConfig(
            transition_weight=0.0,
            change_budget=None,
        ),
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    selection_path = output_dir / f"{split}.selection.jsonl"
    corrected_path = output_dir / f"{split}.corrected.jsonl"
    scored_path = output_dir / f"{split}.scored_candidates.jsonl"

    def load_para_ids(path):
        if not path.exists():
            return set()

        with path.open("r", encoding="utf-8") as f:
            return {
                json.loads(line)["para_id"]
                for line in f
                if line.strip()
            }

    selection_ids = load_para_ids(selection_path)
    corrected_ids = load_para_ids(corrected_path)
    completed_ids = selection_ids & corrected_ids

    if scored_path.exists():
        scored_records = []

        with scored_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record["para_id"] in completed_ids:
                    scored_records.append(line)

        with scored_path.open("w", encoding="utf-8") as f:
            f.writelines(scored_records)

    print(f"Already completed: {len(completed_ids)}")

    changed_paragraphs = 0
    changed_sentences = 0
    total_filtered = 0

    with (
        selection_path.open("a", encoding="utf-8") as selection_file,
        corrected_path.open("a", encoding="utf-8") as corrected_file,
        scored_path.open("a", encoding="utf-8") as scored_file,
    ):
        for index, paragraph in enumerate(paragraphs, start=1):
            if paragraph.para_id in completed_ids:
                continue

            paragraph_candidates = candidates_by_paragraph.get(
                paragraph.para_id, []
            )

            scored_candidates = scorer.score_records(
                paragraph_candidates
            )

            grouped = defaultdict(list)
            for candidate in scored_candidates:
                grouped[candidate.sent_id].append(candidate)

            safe_candidates = []

            for sent_id, group in grouped.items():
                original = next(
                    (c for c in group if c.gen_source == "original"),
                    None,
                )

                if original is not None and original.logp_tok is None:
                    safe_candidates.append(
                        original.model_copy(
                            update={
                                "seq_logp": 0.0,
                                "logp_tok": 0.0,
                            }
                        )
                    )
                else:
                    safe_candidates.extend(
                        candidate
                        for candidate in group
                        if candidate.logp_tok is not None
                    )

            scored_candidates = safe_candidates

            original_by_sent = {
                candidate.sent_id: candidate
                for candidate in scored_candidates
                if candidate.gen_source == "original"
            }

            filtered_candidates = []

            for candidate in scored_candidates:
                if candidate.gen_source == "original":
                    filtered_candidates.append(candidate)
                    continue

                original = original_by_sent.get(candidate.sent_id)

                if (
                    original is not None
                    and candidate.logp_tok is not None
                    and original.logp_tok is not None
                    and candidate.logp_tok - original.logp_tok >= tau
                ):
                    filtered_candidates.append(candidate)

            scored_candidates = filtered_candidates

            for candidate in scored_candidates:
                scored_file.write(candidate.model_dump_json() + "\n")

            features = build_features(
                scored_candidates,
                ner,
                embedding,
            )

            result = run_paragraph(
                paragraph=paragraph,
                candidates=scored_candidates,
                features=features,
                config=config,
            )

            selections = []

            for sent_id, candidate in sorted(
                result.selection.selected.items()
            ):
                reason = (
                    "kept_original"
                    if candidate.gen_source == "original"
                    else f"selected_{candidate.gen_source}"
                )

                selections.append(
                    SelectionItem(
                        sent_id=sent_id,
                        chosen=candidate.candidate_text,
                        reason=reason,
                        n_filtered=result.filtered_counts.get(
                            sent_id, 0
                        ),
                    )
                )

            selection = SelectionRecord(
                para_id=paragraph.para_id,
                selections=selections,
            )

            corrected_text = merge_paragraph(
                paragraph,
                selection,
            )

            selection_file.write(
                selection.model_dump_json() + "\n"
            )
            corrected_file.write(
                json.dumps(
                    {
                        "para_id": paragraph.para_id,
                        "text": corrected_text,
                    },
                    ensure_ascii=False,
                ) + "\n"
            )

            if result.selection.changed_count > 0:
                changed_paragraphs += 1

            changed_sentences += result.selection.changed_count
            total_filtered += sum(result.filtered_counts.values())

            if index % 10 == 0 or index == len(paragraphs):
                selection_file.flush()
                corrected_file.flush()
                scored_file.flush()
                print(
                    f"[{split}] {index}/{len(paragraphs)} paragraphs "
                    f"| changed={changed_sentences} "
                    f"| filtered={total_filtered}",
                    flush=True,
                )

    print(f"Saved selections: {selection_path}")
    print(f"Saved corrections: {corrected_path}")
    print(f"Saved scored candidates: {scored_path}")
    print(f"Paragraphs processed: {len(paragraphs)}")
    print(f"Changed paragraphs: {changed_paragraphs}")
    print(f"Changed sentences: {changed_sentences}")
    print(f"Filtered candidates: {total_filtered}")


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
        default=ROOT / "data" / "processed" / "en",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "en",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tau", type=float, default=0.0)

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    run(
        split=args.split,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        limit=args.limit,
        tau=args.tau,
    )


if __name__ == "__main__":
    main()