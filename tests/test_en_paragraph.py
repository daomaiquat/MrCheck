# -*- coding: utf-8 -*-
"""Kiểm thử dựng bộ đoạn (paragraph_builder) và ghép đoạn (paragraph_pipeline) — không cần ERRANT."""
import json

import pytest

from common.margin_selection import SelectionConfig
from en.data.paragraph_refs import apply_char_edits, build_paragraphs, collapse_ws
from en.paragraph_pipeline import build_choices, essay_of


def test_collapse_ws_mapping():
    text = "  Hi   there ,\tyou  "
    new, mp = collapse_ws(text)
    assert new == "Hi there , you"
    assert len(mp) == len(text) + 1
    assert new[mp[7]:mp[12]] == "there"          # "there" ở vị trí 7..12 trong bản gốc


def test_apply_char_edits():
    t = "He go to school"
    assert apply_char_edits(t, [(3, 5, "goes"), (9, 9, "the "), (0, 2, "She")]) == "She goes to the school"
    with pytest.raises(ValueError):
        apply_char_edits(t, [(0, 5, "x"), (3, 8, "y")])


def test_build_paragraphs(tmp_path):
    text = "He go home.  I like it.\nSecond para is fine.\nThird “para” have error."
    #        0123456789...
    edits = [[3, 5, "goes"],                               # đoạn 1
             [18, 22, None],                               # chỉ phát hiện -> bỏ qua khi tạo gold
             [len(text) - 11, len(text) - 7, "has"],       # đoạn 3: "have" -> "has"
             ]
    (tmp_path / "A.dev.json").write_text(json.dumps({"id": "e1", "text": text, "edits": [[0, edits]]}) + "\n",
                                         encoding="utf-8")
    paras = build_paragraphs(tmp_path, subsets=("A",))
    assert [p.para_id for p in paras] == ["e1-p00", "e1-p01", "e1-p02"]
    assert paras[0].text == "He go home. I like it."          # khoảng trắng kép đã gộp
    assert paras[0].gold == "He goes home. I like it."
    assert paras[0].n_detection_only == 1
    assert paras[1].gold == paras[1].text and paras[1].n_edits == 0
    assert paras[2].text == 'Third "para" have error.'      # ngoặc cong đã chuẩn hóa
    assert paras[2].gold == 'Third "para" has error.'


def test_cross_boundary_edit_drops_both(tmp_path):
    text = "First para end\nSecond para"
    (tmp_path / "A.dev.json").write_text(json.dumps({"id": "e1", "text": text,
                                                     "edits": [[0, [[11, 20, "end. Second"]]]]}) + "\n", encoding="utf-8")
    paras = build_paragraphs(tmp_path, subsets=("A",))
    assert all(p.drop_reason == "edit chạm ranh giới đoạn" for p in paras)


def test_build_choices():
    paras = [{"para_id": "e1-p00", "text": "He go home. It fine.", "sent_spans": [[0, 11], [12, 20]]}]
    pools = {"e1-p00-s00": [{"candidate_text": "He go home.", "gen_source": "original", "beam_rank": None, "logp_tok": -1.0, "pll_tok": -5},
                            {"candidate_text": "He goes home.", "gen_source": "t5", "beam_rank": 0, "logp_tok": -0.3, "pll_tok": -4}]}
    ch = build_choices(paras, pools, SelectionConfig(w_logp=1.0, tau=float("-inf")))
    assert ch["A"] == [[None, None]]
    assert ch["B"] == [["He goes home.", None]]               # câu 2 không có ứng viên -> giữ nguyên
    assert ch["C"] == [["He goes home.", None]]
    assert essay_of("2019-p03") == "2019" and essay_of("a-p1-p02") == "a-p1"
