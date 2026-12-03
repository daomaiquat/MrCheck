import pytest

from common.paragraph_merger import merge_paragraph
from common.schema import (
    ParagraphRecord,
    SelectionItem,
    SelectionRecord,
)


def make_paragraph(text, spans, para_id="p1"):
    return ParagraphRecord(
        para_id=para_id,
        lang="en",
        text=text,
        split="tune",
        origin="test",
        sent_spans=spans,
    )


def make_selection(chosen, para_id="p1"):
    return SelectionRecord(
        para_id=para_id,
        selections=[
            SelectionItem(
                sent_id=i,
                chosen=sentence,
                reason="test",
                n_filtered=0,
            )
            for i, sentence in enumerate(chosen)
        ],
    )


def test_merge_replaces_sentences():
    paragraph = make_paragraph(
        "This are wrong. This is correct.",
        [(0, 15), (16, 32)],
    )
    selection = make_selection([
        "This is wrong.",
        "This is correct.",
    ])

    result = merge_paragraph(paragraph, selection)

    assert result == "This is wrong. This is correct."


def test_preserve_original_whitespace():
    text = 'First sentence.\n  "Second sentence."  '
    paragraph = make_paragraph(
        text,
        [(0, 15), (18, 36)],
    )
    selection = make_selection([
        "First sentence!",
        '"Second sentence!"',
    ])

    result = merge_paragraph(paragraph, selection)

    assert result == 'First sentence!\n  "Second sentence!"  '


def test_merge_single_sentence():
    paragraph = make_paragraph("This are wrong.", [(0, 15)])
    selection = make_selection(["This is wrong."])

    assert merge_paragraph(paragraph, selection) == "This is wrong."


def test_reject_mismatched_para_id():
    paragraph = make_paragraph("Hello.", [(0, 6)], para_id="p1")
    selection = make_selection(["Hello!"], para_id="p2")

    with pytest.raises(ValueError, match="para_id"):
        merge_paragraph(paragraph, selection)


def test_reject_missing_selection():
    paragraph = make_paragraph(
        "First. Second.",
        [(0, 6), (7, 14)],
    )
    selection = make_selection(["First!"])

    with pytest.raises(ValueError, match="sent_ids"):
        merge_paragraph(paragraph, selection)


def test_reject_extra_selection():
    paragraph = make_paragraph("Hello.", [(0, 6)])
    selection = make_selection(["Hello!", "Extra."])

    with pytest.raises(ValueError, match="sent_ids"):
        merge_paragraph(paragraph, selection)