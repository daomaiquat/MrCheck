# -*- coding: utf-8 -*-
"""Kiểm thử en/evaluation/errant_wrapper.py (phần không cần cài ERRANT chạy mọi nơi;
phần gọi ERRANT thật tự bỏ qua nếu chưa cài)."""
import importlib.util

import pytest

from en.data.m2_loader import DEFAULT_OUT, parse_m2
from en.evaluation.errant_wrapper import (_prf, hyp_to_m2, parse_compare_output, score_m2)

REF = """S He go to school .
A 1 2|||R:VERB:SVA|||goes|||REQUIRED|||-NONE-|||0

S I like it .
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0

S This are sentence .
A 1 2|||R:VERB:SVA|||is|||REQUIRED|||-NONE-|||0
A 2 2|||M:DET|||a|||REQUIRED|||-NONE-|||0
A 3 3|||UNK|||-NONE-|||REQUIRED|||-NONE-|||0
"""
HYP = """S He go to school .
A 1 2|||R:VERB:SVA|||goes|||REQUIRED|||-NONE-|||0

S I like it .
A 2 3|||R:PRON|||them|||REQUIRED|||-NONE-|||0

S This are sentence .
A 1 2|||R:VERB:SVA|||was|||REQUIRED|||-NONE-|||0
A 3 3|||M:PUNCT|||!|||REQUIRED|||-NONE-|||0
"""


def m2(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return parse_m2(p)


def test_score_m2_correction_and_detection(tmp_path):
    ref, hyp = m2(tmp_path, "r.m2", REF), m2(tmp_path, "h.m2", HYP)
    c = score_m2(hyp, ref)
    # TP: goes. FP: them, was, "!". FN: is, a  (UNK không tính khi chấm sửa)
    assert (c["TP"], c["FP"], c["FN"]) == (1, 3, 2)
    d = score_m2(hyp, ref, detection=True)
    # Phát hiện chỉ cần đúng vị trí: (1,2) câu 1, (1,2) câu 3, (3,3) câu 3 trùng UNK -> 3 TP
    assert (d["TP"], d["FP"], d["FN"]) == (3, 1, 1)
    assert score_m2(ref, ref)["F0.5"] == 1.0


def test_prf_conventions_match_errant():
    assert _prf(0, 0, 10) == (1.0, 0.0, 0.0)     # không sửa gì: P = 1, R = 0
    assert _prf(0, 0, 0) == (1.0, 1.0, 1.0)
    assert _prf(1, 3, 2) == (0.25, 0.3333, 0.2632)


def test_score_m2_rejects_misaligned(tmp_path):
    ref = m2(tmp_path, "r.m2", REF)
    with pytest.raises(ValueError):
        score_m2(ref[:2], ref)
    with pytest.raises(ValueError):
        score_m2(list(reversed(ref)), ref)


ERRANT_STDOUT = """
=========== Span-Based Correction ============
TP	FP	FN	Prec	Rec	F0.5
1	3	2	0.25	0.3333	0.2632
==============================================
"""
ERRANT_CAT_STDOUT = """
===================== Span-Based Correction ======================
Category       TP       FP       FN       P        R        F0.5
M:DET          0        0        1        1.0      0.0      0.0
R:VERB:SVA     1        1        1        0.5      0.5      0.5

=========== Span-Based Correction ============
TP	FP	FN	Prec	Rec	F0.5
1	3	2	0.25	0.3333	0.2632
==============================================
"""


def test_parse_compare_output():
    r = parse_compare_output(ERRANT_STDOUT)
    assert r == {"TP": 1, "FP": 3, "FN": 2, "P": 0.25, "R": 0.3333, "F0.5": 0.2632}
    rc = parse_compare_output(ERRANT_CAT_STDOUT)
    assert rc["categories"]["R:VERB:SVA"]["TP"] == 1 and rc["categories"]["M:DET"]["FN"] == 1
    with pytest.raises(RuntimeError):
        parse_compare_output("Traceback ...")


class FakeEdit:
    def __init__(self, line):
        self.line = line

    def to_m2(self, coder):
        return self.line


class FakeAnnotator:
    """Giả lập ERRANT: sửa 'go' -> 'goes' thì sinh một edit, còn lại không có edit."""
    def parse(self, text, tokenise=False):
        return (text, tokenise)

    def annotate(self, orig, cor):
        if orig[0] != cor[0].replace("goes", "go"):
            raise AssertionError("câu không khớp")
        return [FakeEdit("A 1 2|||R:VERB:SVA|||goes|||REQUIRED|||-NONE-|||0")] if "goes" in cor[0] else []


def test_hyp_to_m2_with_fake_annotator(tmp_path):
    out = hyp_to_m2(["He go .", "I am ."], ["He goes .", "I am ."], annotator=FakeAnnotator(), progress=False)
    hyp = m2(tmp_path, "h.m2", out)
    assert [s.source_tok for s in hyp] == ["He go .", "I am ."]
    assert hyp[0].edits[0].correction == "goes" and hyp[1].edits[0].type == "noop"
    with pytest.raises(ValueError):
        hyp_to_m2(["a"], ["a", "b"], annotator=FakeAnnotator(), progress=False)


# ---------- ERRANT thật: chỉ chạy khi đã cài và đã chạy m2_loader ----------
@pytest.mark.skipif(importlib.util.find_spec("errant") is None or not (DEFAULT_OUT / "tune.m2").is_file(),
                    reason="cần cài errant và chạy `python -m en.data.m2_loader` trước")
def test_errant_compare_matches_python_on_ref(tmp_path):
    from en.evaluation.errant_wrapper import errant_compare
    ref_path = DEFAULT_OUT / "tune.m2"
    official = errant_compare(ref_path, ref_path)
    assert official["F0.5"] == 1.0
    mine = score_m2(parse_m2(ref_path), parse_m2(ref_path))
    assert (official["TP"], official["FP"], official["FN"]) == (mine["TP"], mine["FP"], mine["FN"])
