import pytest
from common.invariants import check_invariants
from common.paragraph_merger import merge_sentence_spans
from common.sentence_splitter import split_sentences_with_spans


@pytest.mark.parametrize("text", ["", " \r\n\t", "Câu lặp. Câu lặp.",
    "  Câu một!\r\n\tCâu hai.  ", "Một câu\ngiữa dòng. Câu cuối", '"Xin chào!" Câu sau.'])
def test_original_identity(text):
    spans = split_sentences_with_spans(text)
    chosen = [text[s:e] for s, e in spans]
    result = merge_sentence_spans(text, spans, chosen)
    assert result.encode("utf-8") == text.encode("utf-8")
    check_invariants(text, spans, chosen, result)


def test_repeated_positions_are_independent_and_gaps_preserved():
    text = "  Lỗi này.\r\n\tLỗi này.  "
    spans = split_sentences_with_spans(text)
    chosen = ["Đã sửa.", "Lỗi này."]
    result = merge_sentence_spans(text, spans, chosen)
    assert result == "  Đã sửa.\r\n\tLỗi này.  "
    check_invariants(text, spans, chosen, result)


def test_refuse_sentence_count_change_and_uncovered_text():
    with pytest.raises(ValueError):
        merge_sentence_spans("Một câu.", [[0, 8]], ["Hai câu. Câu nữa."])
    with pytest.raises(ValueError):
        merge_sentence_spans("Mất chữ. Còn chữ.", [[9, 16]], ["Còn chữ."])
    with pytest.raises(ValueError):
        merge_sentence_spans("Một câu.", [[0, 8]], [])


def test_detect_absorbed_neighbor():
    text = "Câu một. Câu hai."
    spans = split_sentences_with_spans(text)
    chosen = ["Câu một", "Câu hai."]
    result = merge_sentence_spans(text, spans, chosen)
    with pytest.raises(AssertionError, match="boundaries"):
        check_invariants(text, spans, chosen, result)
