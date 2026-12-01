# -*- coding: utf-8 -*-
"""Kiểm thử bộ tách câu có offset và bộ ghép đoạn (plan I.4.1, I.4.5) — chạy trong CI."""
import pytest

from common.paragraph_merger import check_invariants, merge
from common.sentence_splitter import split_sentences, split_spans

CASES = [
    ("I like it. You like it too!  Really?", ["I like it.", "You like it too!", "Really?"]),
    ("Mr. Smith met Dr. Lee at 3.5 p.m. in the U.S. today. He was happy.",
     ["Mr. Smith met Dr. Lee at 3.5 p.m. in the U.S. today.", "He was happy."]),
    ("Tôi sống ở TP.HCM. Tôi thích táo, cam, v.v. Còn bạn?", ["Tôi sống ở TP.HCM.", "Tôi thích táo, cam, v.v.", "Còn bạn?"]),
    ("J. K. Rowling wrote it. So do I. Yes", ["J. K. Rowling wrote it.", "So do I.", "Yes"]),
    ('He asked "what are you doing?" and left. Then he came back.',
     ['He asked "what are you doing?" and left.', "Then he came back."]),
    ('She said "Stop." He stopped.', ['She said "Stop."', "He stopped."]),
    ("Wait... I know. Fine…  Ok", ["Wait...", "I know.", "Fine…", "Ok"]),
    ("Line one without dot\nLine two.\n\nNew para", ["Line one without dot", "Line two.", "New para"]),
    ("I bought No. 5 yesterday. I said no. Then I left.", ["I bought No. 5 yesterday.", "I said no.", "Then I left."]),
    ("", []),
    ("   ", []),
    ("time.I went home", ["time.I went home"]),      # "I" + dấu cách: không đủ chắc để tách
    ("my favorite sport.My favorite team is MU.", ["my favorite sport.", "My favorite team is MU."]),
    ("Written by J.R.R. Tolkien. Then", ["Written by J.R.R. Tolkien.", "Then"]),
]


@pytest.mark.parametrize("text, expected", CASES)
def test_split(text, expected):
    assert split_sentences(text) == expected
    spans = split_spans(text)
    assert [text[s:e] for s, e in spans] == expected
    assert check_invariants(text, spans) == []


def test_merge_keeps_whitespace_and_repeats():
    text = "  He go home.\n\nHe go home.   Bye "
    spans = split_spans(text)
    assert len(spans) == 3                                      # câu lặp vẫn giữ đủ vị trí
    out = merge(text, spans, ["He goes home.", None, "Goodbye."])
    assert out == "  He goes home.\n\nHe go home.   Goodbye. "
    assert merge(text, spans, [None] * 3) == text
    assert merge("", [], []) == ""
    with pytest.raises(ValueError):
        merge(text, spans, [None])


def test_check_invariants_detects_errors():
    text = "A b. C d."
    assert check_invariants(text, [(0, 4), (3, 9)])             # chồng lấn
    assert check_invariants(text, [(0, 4)])                     # mất "C d."
