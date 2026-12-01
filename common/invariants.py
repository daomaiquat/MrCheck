"""Runtime checks for offsets, original identity, and ordered span replacement."""
from common.paragraph_merger import merge_paragraph, validate_spans


def check_invariants(text, spans, replacements, result):
    validate_spans(text, spans)
    originals = [text[start:end] for start, end in spans]
    if merge_paragraph(text, spans, originals) != text:
        raise AssertionError("Selecting originals must be byte-identical")
    if merge_paragraph(text, spans, replacements) != result:
        raise AssertionError("Output does not match ordered span replacement")
    if len(spans) != len(replacements):
        raise AssertionError("Sentence positions lost")
    # Also verify new boundaries, as a replacement can absorb an adjacent sentence.
    from common.sentence_splitter import split_sentences_with_spans
    expected = []
    cursor = 0
    previous_end = 0
    for (start, end), replacement in zip(spans, replacements):
        cursor += start - previous_end
        expected.append([cursor, cursor + len(replacement)])
        cursor += len(replacement)
        previous_end = end
    if split_sentences_with_spans(result) != expected:
        raise AssertionError("Output sentence boundaries or order changed")
    return {"original_identity": True, "ordered_spans": True,
            "outside_spans_preserved": True, "sentence_count": len(spans)}
