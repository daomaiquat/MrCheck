# -*- coding: utf-8 -*-
"""Kiểm thử pipeline tiếng Anh và hàm diff của demo bằng mô hình giả (không cần GPU/tải mô hình)."""
from common.margin_selection import SelectionConfig
from en.margin_pipeline import EnglishPipeline
from scripts.demo_en import diff_html


class FakeGen:
    name = "fake-t5"

    def generate(self, sources):
        table = {"He go home.": ["He goes home.", "He went home."], "It are fine.": ["It is fine."]}
        return [table.get(s, []) for s in sources]

    def score(self, sources, targets):
        # bản sửa có logp cao hơn câu gốc
        return [(-1.0 if s == t else -0.2, 4) for s, t in zip(sources, targets)]


class FakeScorer:
    def score(self, texts, progress=True):
        return [-4.0 if ("goes" in t or " is " in t) else -5.0 for t in texts]


def test_pipeline_end_to_end():
    pipe = EnglishPipeline(FakeGen(), FakeScorer(), SelectionConfig(w_logp=0.8, w_pll=0.2, tau=0.0))
    text = "  He go home.\nIt are fine.  Bye now."
    out = pipe.correct(text)
    assert out["corrected"] == "  He goes home.\nIt is fine.  Bye now."      # giữ nguyên khoảng trắng/xuống dòng
    assert out["top1"] == "  He goes home.\nIt is fine.  Bye now."
    assert [s["reason"] for s in out["sentences"]] == ["accepted", "accepted", "no_valid_candidate"]
    strict = EnglishPipeline(FakeGen(), FakeScorer(), SelectionConfig(w_logp=0.8, w_pll=0.2, tau=99.0))
    assert strict.correct(text)["corrected"] == text                         # τ rất lớn -> giữ nguyên


def test_pipeline_empty():
    pipe = EnglishPipeline(FakeGen(), FakeScorer(), SelectionConfig())
    assert pipe.correct("   ")["corrected"] == "   "


def test_diff_html():
    h = diff_html("He go <home>.", "He goes <home>.")
    assert "<del" in h and "goes" in h and "&lt;home&gt;" in h
