import json
from pathlib import Path
import re

class ParagraphBuilder:
    def load_jsonl(self, path: str | Path) -> list[dict]:
        path = Path(path)
        records = []

        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at line {line_number}"
                    ) from exc

                if not isinstance(record, dict):
                    raise ValueError(
                        f"Record at line {line_number} must be an object"
                    )

                if "text" not in record or "edits" not in record:
                    raise ValueError(
                        f"Missing text or edits at line {line_number}"
                    )

                records.append(record)

        return records

    def apply_edits(
        self,
        text: str,
        edits: list,
        annotator_id: int | str = 0,
    ) -> str:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        selected = []

        for annotation in edits:
            if not isinstance(annotation, list) or len(annotation) != 2:
                raise ValueError("Invalid annotation format")

            current_id, current_edits = annotation

            if str(current_id) != str(annotator_id):
                continue

            selected.extend(current_edits)

        selected = [
            edit
            for edit in selected
            if len(edit) == 3 and edit[2] is not None
        ]

        selected.sort(key=lambda edit: (edit[0], edit[1]), reverse=True)

        result = text
        previous_start = len(text) + 1

        for start, end, correction in selected:
            if not isinstance(start, int) or not isinstance(end, int):
                raise ValueError("Edit offsets must be integers")

            if not isinstance(correction, str):
                raise ValueError("Correction must be a string")

            if not (0 <= start <= end <= len(text)):
                raise ValueError("Invalid edit offsets")

            if end > previous_start:
                raise ValueError("Overlapping edits are not supported")

            result = result[:start] + correction + result[end:]
            previous_start = start

        return result

    def split_paragraphs(self, text: str) -> list[tuple[int, int]]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        spans = []

        for match in re.finditer(r"\S(?:.*?\S)?(?=\s*(?:\r?\n\s*){2,}|\Z)", text, re.DOTALL):
            start, end = match.span()
            spans.append((start, end))

        return spans
    
    def find_boundary_edits(
        self,
        text: str,
        edits: list,
        annotator_id: int | str = 0,
    ) -> set[int]:
        spans = self.split_paragraphs(text)
        boundary_paragraphs = set()

        separators = [
            (spans[i][1], spans[i + 1][0])
            for i in range(len(spans) - 1)
        ]

        for annotation in edits:
            current_id, current_edits = annotation

            if str(current_id) != str(annotator_id):
                continue

            for start, end, correction in current_edits:
                if correction is None:
                    continue

                for index, (sep_start, sep_end) in enumerate(separators):
                    if start == end:
                        touches = sep_start <= start <= sep_end
                    else:
                        touches = start < sep_end and end > sep_start

                    if touches:
                        boundary_paragraphs.update({index, index + 1})

        return boundary_paragraphs
    
    
    def build_record(
        self,
        record: dict,
        annotator_id: int | str = 0,
    ) -> dict:
        source = record["text"]
        edits = record["edits"]

        source_spans = self.split_paragraphs(source)

        excluded = self.find_boundary_edits(
            source,
            edits,
            annotator_id,
        )

        annotations = [
            annotation
            for annotation in edits
            if str(annotation[0]) == str(annotator_id)
        ]

        paragraphs = []

        for index, (start, end) in enumerate(source_spans):
            original = source[start:end]

            if index in excluded:
                gold = None
            else:
                local_edits = []

                for _, current_edits in annotations:
                    for edit_start, edit_end, correction in current_edits:
                        if correction is None:
                            continue

                        if start <= edit_start <= edit_end <= end:
                            local_edits.append([
                                edit_start - start,
                                edit_end - start,
                                correction,
                            ])

                gold = self.apply_edits(
                    original,
                    [[annotator_id, local_edits]],
                    annotator_id,
                )

            paragraphs.append({
                "paragraph_index": index,
                "source": original,
                "gold": gold,
                "excluded": index in excluded,
            })

        return {
            "essay_id": record.get("id"),
            "userid": record.get("userid"),
            "cefr": record.get("cefr"),
            "paragraphs": paragraphs,
            "excluded_count": len(excluded),
        }

    
    def check_sentence_alignment(self, paragraph: dict) -> dict:
        from common.sentence_splitter import split_sentences

        if paragraph["excluded"]:
            return {
                "source_sentences": None,
                "gold_sentences": None,
                "matched": False,
                "excluded": True,
            }

        source_spans = split_sentences(paragraph["source"])
        gold_spans = split_sentences(paragraph["gold"])

        source_count = len(source_spans)
        gold_count = len(gold_spans)

        return {
            "source_sentences": source_count,
            "gold_sentences": gold_count,
            "matched": source_count == gold_count,
            "excluded": False,
        }


    def build_dataset(
        self,
        paths: list[str | Path],
        annotator_id: int | str = 0,
    ) -> dict:
        all_paragraphs = []
        file_stats = []

        total_essays = 0
        total_paragraphs = 0
        total_matched = 0
        total_mismatched = 0
        total_excluded = 0

        for path in paths:
            path = Path(path)
            records = self.load_jsonl(path)

            matched = mismatched = excluded = paragraphs_count = 0

            for record in records:
                result = self.build_record(record, annotator_id)

                for paragraph in result["paragraphs"]:
                    alignment = self.check_sentence_alignment(paragraph)

                    paragraph_data = {
                        **paragraph,
                        "essay_id": result["essay_id"],
                        "userid": result["userid"],
                        "cefr": result["cefr"],
                        "alignment": alignment,
                        "source_file": path.name,
                    }
                    all_paragraphs.append(paragraph_data)
                    paragraphs_count += 1

                    if alignment["excluded"]:
                        excluded += 1
                    elif alignment["matched"]:
                        matched += 1
                    else:
                        mismatched += 1

            file_stats.append({
                "file": path.name,
                "essays": len(records),
                "paragraphs": paragraphs_count,
                "matched": matched,
                "mismatched": mismatched,
                "excluded": excluded,
            })

            total_essays += len(records)
            total_paragraphs += paragraphs_count
            total_matched += matched
            total_mismatched += mismatched
            total_excluded += excluded

        aligned_count = total_matched + total_mismatched

        return {
            "paragraphs": all_paragraphs,
            "file_stats": file_stats,
            "stats": {
                "essays": total_essays,
                "paragraphs": total_paragraphs,
                "matched": total_matched,
                "mismatched": total_mismatched,
                "excluded": total_excluded,
                "alignment_rate": (
                    total_matched / aligned_count
                    if aligned_count else 0.0
                ),
            },
        }
