from common.schema import ParagraphRecord, SelectionRecord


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