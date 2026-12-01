import pytest
from common.sentence_splitter import split_sentences_with_spans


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
