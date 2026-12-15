# -*- coding: utf-8 -*-
"""Kiểm thử en/data/m2_dev_loader.py. Chạy: python -m pytest tests/test_en_m2_loader.py -q"""
import json

import pytest

from en.data.m2_dev_loader import (DEFAULT_JSON_DIR, DEFAULT_M2, AlignmentError, M2Edit, M2FormatError,
                               apply_edits, assign_splits, attach_essays, detokenize, load_dev,
                               parse_m2)

SAMPLE = """S This are gramamtical sentence .
A 1 2|||R:VERB:SVA|||is|||REQUIRED|||-NONE-|||0
A 2 2|||M:DET|||a|||REQUIRED|||-NONE-|||0
A 2 3|||R:SPELL|||grammatical|||REQUIRED|||-NONE-|||0

S Maybe I 'll change my mind , maybe not .
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0

S I consider that is more convenient .
A 2 3|||R:PRON|||it|||REQUIRED|||-NONE-|||0
A 3 4|||U:VERB||||||REQUIRED|||-NONE-|||0
A 5 5|||UNK|||-NONE-|||REQUIRED|||-NONE-|||0

S He go to to school .
A 1 2|||R:VERB:SVA|||goes|||REQUIRED|||-NONE-|||0
A 3 4|||U:OTHER||||||REQUIRED|||-NONE-|||0
A 4 5|||R:NOUN|||the school every day|||REQUIRED|||-NONE-|||0
"""


@pytest.fixture
def sample(tmp_path):
    p = tmp_path / "s.m2"
    p.write_text(SAMPLE, encoding="utf-8")
    return parse_m2(p)


def test_parse_and_gold(sample):
    assert len(sample) == 4
    assert [" ".join(s.gold_tokens()) for s in sample] == [
        "This is a grammatical sentence .",
        "Maybe I 'll change my mind , maybe not .",          # noop: giữ nguyên
        "I consider it more convenient .",                  # UNK: không có bản sửa, bỏ qua
        "He goes to the school every day .",               # sửa nhiều token
    ]
    assert [s.has_error() for s in sample] == [True, False, True, True]
    assert sample[2].correction_edits()[1].operation == "U"


def test_windows_line_endings(tmp_path):
    p = tmp_path / "w.m2"
    p.write_bytes(SAMPLE.replace("\n", "\r\n").encode("utf-8"))
    assert len(parse_m2(p)) == 4


@pytest.mark.parametrize("bad", [
    "X oops\n",
    "S a b .\nA 0 1|||R:NOUN|||c|||REQUIRED|||0\n",          # thiếu trường
    "S a b .\nA 0 9|||R:NOUN|||c|||REQUIRED|||-NONE-|||0\n",  # span vượt câu
])
def test_format_errors(tmp_path, bad):
    p = tmp_path / "bad.m2"
    p.write_text(bad, encoding="utf-8")
    with pytest.raises(M2FormatError):
        parse_m2(p)


def test_overlapping_edits_rejected():
    edits = [M2Edit(0, 2, "R:X", "a", 0), M2Edit(1, 3, "R:Y", "b", 0)]
    with pytest.raises(M2FormatError):
        apply_edits(["w", "x", "y", "z"], edits)


def test_coder_filter():
    edits = [M2Edit(0, 1, "R:X", "A", 0), M2Edit(0, 1, "R:X", "B", 1)]
    assert apply_edits(["w"], edits, coder=0) == ["A"]
    assert apply_edits(["w"], edits, coder=1) == ["B"]


@pytest.mark.parametrize("toks, text", [
    ("It 's difficult , is n't it ?", "It's difficult, isn't it?"),
    ('the question " what are you doing ? " if', 'the question "what are you doing?" if'),
    ("Thank you for your e - mail ( really ) ..", "Thank you for your e-mail (really).."),
    ("I paid $ 5 , 50 % off .", "I paid $5, 50% off."),
    # Giới hạn đã biết: gạch ngang giữa hai chữ luôn bị coi là gạch nối từ ghép
    ("We wo n't go - never .", "We won't go-never."),
])
def test_detokenize(toks, text):
    assert detokenize(toks.split()) == text


def _write_json(tmp_path, sub, essays):
    (tmp_path / f"{sub}.dev.json").write_text(
        "".join(json.dumps(e) + "\n" for e in essays), encoding="utf-8")


def test_attach_essays_and_split(tmp_path):
    m2 = tmp_path / "x.m2"
    m2.write_text(
        "S I don 't know .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n\n"
        "S It 's \" fine \" .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n\n"
        "S Bye .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n\n"
        "S Native text here .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n", encoding="utf-8")
    sents = parse_m2(m2)
    # Văn bản gốc dùng ngoặc cong + xuống dòng: phải được chuẩn hóa như json_to_m2.py
    _write_json(tmp_path, "A", [{"id": "a1", "cefr": "A1", "text": "I don't know. It’s “fine”."},
                                {"id": "a2", "cefr": "A2", "text": "\nBye.\n"}])
    _write_json(tmp_path, "N", [{"id": "n1", "cefr": "N", "text": "Native text  here."}])
    attach_essays(sents, tmp_path, subsets=("A", "N"))
    assert [(s.essay_id, s.sent_in_essay, s.subset) for s in sents] == [
        ("a1", 0, "A"), ("a1", 1, "A"), ("a2", 0, "A"), ("n1", 0, "N")]
    assert sents[1].sent_id == "a1-001"

    split1 = assign_splits(sents, tune_ratio=0.5, seed=1)
    split2 = assign_splits(sents, tune_ratio=0.5, seed=1)
    assert split1 == split2                                   # cùng seed -> cùng kết quả
    assert {s.split for s in sents if s.essay_id == "a1"} in ({"tune"}, {"final"})


def test_attach_essays_mismatch(tmp_path):
    m2 = tmp_path / "x.m2"
    m2.write_text("S Hello world .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n", encoding="utf-8")
    _write_json(tmp_path, "A", [{"id": "a1", "text": "Goodbye world."}])
    with pytest.raises(AlignmentError):
        attach_essays(parse_m2(m2), tmp_path, subsets=("A",))


# ---------- dữ liệu thật (bỏ qua nếu máy chưa có data_en/) ----------
@pytest.mark.skipif(not DEFAULT_M2.is_file() or not DEFAULT_JSON_DIR.is_dir(),
                    reason="chưa có data_en/wi+locness")
def test_real_dev():
    sents = load_dev()
    assert len(sents) == 4384
    assert len({s.essay_id for s in sents}) == 350
    assert all(s.essay_id and s.split in ("tune", "final") for s in sents)
    tune = {s.essay_id for s in sents if s.split == "tune"}
    final = {s.essay_id for s in sents if s.split == "final"}
    assert not tune & final                                    # không bài nào nằm ở cả hai
    for sub, n in {"A": 1037, "B": 1290, "C": 1069, "N": 988}.items():
        assert sum(s.subset == sub for s in sents) == n
    noop = [s for s in sents if not s.has_error()]
    assert all(s.gold_tokens() == s.tokens for s in noop)
