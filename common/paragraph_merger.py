"""Replace sentence spans without touching inter-sentence characters."""
from collections.abc import Sequence
from common.schema import ParagraphRecord, SelectionRecord
from common.sentence_splitter import split_sentences_with_spans


def validate_spans(text: str, spans: Sequence[Sequence[int]]) -> None:
    cursor = 0
    for span in spans:
        if len(span) != 2:
            raise ValueError("Each span needs start and end")
        start, end = span
        if not (isinstance(start, int) and isinstance(end, int)
                and cursor <= start < end <= len(text)):
            raise ValueError(f"Invalid or overlapping span: {span}")
        if text[cursor:start].strip():
            raise ValueError("Non-whitespace characters outside sentence spans")
        cursor = end
    if text[cursor:].strip():
        raise ValueError("Uncovered text after final sentence")


def merge_sentence_spans(text: str, spans: Sequence[Sequence[int]],
                    replacements: Sequence[str]) -> str:
    validate_spans(text, spans)
    if len(spans) != len(replacements):
        raise ValueError("Exactly one replacement per sentence is required")
    parts = []
    cursor = 0
    for (start, end), replacement in zip(spans, replacements):
        if not isinstance(replacement, str) or not replacement.strip():
            raise ValueError("Empty or non-string sentence replacement")
        if replacement != text[start:end] and len(split_sentences_with_spans(replacement)) != 1:
            raise ValueError("Replacement changes the sentence count")
        parts.extend((text[cursor:start], replacement))
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def merge_paragraph(
    paragraph: ParagraphRecord,
    selection: SelectionRecord,
) -> str:
    if paragraph.para_id != selection.para_id:
        raise ValueError("Paragraph and selection para_id do not match")

    spans = paragraph.sent_spans
    selections = {
        item.sent_id: item.chosen
        for item in selection.selections
    }

    expected_ids = set(range(len(spans)))
    actual_ids = set(selections)

    if actual_ids != expected_ids:
        raise ValueError(
            "Selection sent_ids must match paragraph sentence indices"
        )

    parts = []
    cursor = 0

    for sent_id, (start, end) in enumerate(spans):
        if start < cursor or end > len(paragraph.text):
            raise ValueError("Invalid or overlapping sentence spans")

        parts.append(paragraph.text[cursor:start])
        parts.append(selections[sent_id])
        cursor = end

    parts.append(paragraph.text[cursor:])

    return "".join(parts)
