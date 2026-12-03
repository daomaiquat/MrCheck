import pytest
from common.sentence_splitter import split_sentences, split_sentences_with_spans


@pytest.mark.parametrize("text,expected", [
    ("", []), (" \n\t ", []),
    ("Tôi nghĩ... rồi đi. Anh ở lại…", ["Tôi nghĩ... rồi đi.", "Anh ở lại…"]),
    ("Ở TP.HCM, giá là 3.14 đồng. Câu cuối", ["Ở TP.HCM, giá là 3.14 đồng.", "Câu cuối"]),
    ('Ông nói: "Đi đi." Anh về.', ['Ông nói: "Đi đi."', "Anh về."]),
    ("PGS. TS. An làm việc tại TP.HCM. Hôm sau ông về.",
     ["PGS. TS. An làm việc tại TP.HCM.", "Hôm sau ông về."]),
    ("Đây là câu\nxuống dòng giữa chừng.\nCâu sau.", ["Đây là câu\nxuống dòng giữa chừng.", "Câu sau."]),
    ("Câu lặp. Câu lặp.", ["Câu lặp.", "Câu lặp."]),
    ("Dr. Smith paid 3.14 dollars. He left!", ["Dr. Smith paid 3.14 dollars.", "He left!"]),
])
def test_boundaries(text, expected):
    spans = split_sentences_with_spans(text)
    assert [text[s:e] for s, e in spans] == expected
    assert spans == sorted(spans)


def test_offsets_are_character_offsets_and_no_normalization():
    text = "Môi trường. Môi trường."
    spans = split_sentences_with_spans(text)
    assert spans[0][0] == 0
    assert spans[1][0] == spans[0][1] + 1
    assert text[spans[0][0]:spans[0][1]] == text[spans[1][0]:spans[1][1]]


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "Hello. How are you?",
            ["Hello.", "How are you?"],
        ),
        (
            'He said, "I am fine." Then left.',
            ['He said, "I am fine."', "Then left."],
        ),
        (
            "Dr. Smith lives in the U.S. He works here.",
            ["Dr. Smith lives in the U.S.", "He works here."],
        ),
        (
            "The value is 3.14. It is correct.",
            ["The value is 3.14.", "It is correct."],
        ),
        (
            "I don't know... Maybe later.",
            ["I don't know...", "Maybe later."],
        ),
        (
            "First sentence.\nSecond sentence.",
            ["First sentence.", "Second sentence."],
        ),
        (
            "This is the final sentence",
            ["This is the final sentence"],
        ),
        (
            "Hello?! Are you there?",
            ["Hello?!", "Are you there?"],
        ),
    ],
)
def test_english_sentence_splitting(text, expected):
    spans = split_sentences(text)
    actual = [text[start:end] for start, end in spans]

    assert actual == expected


def test_offsets_match_original_text():
    text = 'Hello.  "Goodbye."'
    spans = split_sentences(text)

    assert spans == [(0, 6), (8, 18)]


def test_empty_input():
    assert split_sentences("") == []
    assert split_sentences("   \n  ") == []


def test_sentence_spans_are_ordered_and_non_overlapping():
    text = "First. Second. Third."
    spans = split_sentences(text)

    for i, (start, end) in enumerate(spans):
        assert 0 <= start < end <= len(text)

        if i > 0:
            assert start >= spans[i - 1][1]

def test_repeated_punctuation_with_spaces():
    text = "The first movies , were amazing ! !"
    spans = split_sentences(text)

    assert len(spans) == 1
    assert text[spans[0][0]:spans[0][1]] == text


def test_trailing_colon_is_not_separate_sentence():
    text = "Forgive me . :"
    spans = split_sentences(text)

    assert len(spans) == 1


def test_ellipsis_inside_sentence():
    text = "Just ... start talking !"
    spans = split_sentences(text)

    assert len(spans) == 1


def test_question_inside_quotes():
    text = 'It is difficult to answer "what are you going to do?" if you are unsure.'
    spans = split_sentences(text)

    assert len(spans) == 1


def test_sentence_boundary_after_quoted_question():
    text = '"How are you?" I hope you are well.'
    spans = split_sentences(text)

    assert len(spans) == 2
