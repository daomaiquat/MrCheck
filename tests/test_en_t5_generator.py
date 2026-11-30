# -*- coding: utf-8 -*-
"""Kiểm thử pool ứng viên + luồng run B bằng mô hình giả (không cần torch/GPU)."""
import json

from common.candidate_pool import build_pool, normalize_output, sentence_count
from en.candidate_generators.t5_generator import run


def test_normalize_output():
    assert normalize_output("  He  goes home .  ", "He go home .") == "He goes home."
    assert normalize_output("he goes home.", "he go home", drop_added_final_period=True) == "he goes home"
    assert normalize_output("He goes home", "he go home", match_initial_case=True) == "he goes home"
    assert normalize_output("He goes home.", "he go home.") == "He goes home."     # mặc định không đụng


def test_sentence_count():
    assert sentence_count("I like it. You like it too.") == 2
    assert sentence_count("I paid 3.5 dollars.") == 1


def test_build_pool_filters():
    src = "He go to school."
    pool, st = build_pool(src, {"t5": ["He goes to school.", "He goes to school .", "He go to school.",
                                       "", "He goes. To school."]})
    assert [c.candidate_text for c in pool] == ["He go to school.", "He goes to school."]
    assert pool[0].gen_source == "original" and pool[0].beam_rank is None
    assert pool[1].beam_rank == 0
    assert (st.dropped_duplicate, st.dropped_same_as_source, st.dropped_empty, st.dropped_sentence_count) == (1, 1, 1, 1)
    assert st.top1_unchanged == {"t5": False}


class FakeGen:
    name = "fake-t5"
    n_too_long = 0

    def config(self):
        return {"model": self.name}

    def generate(self, sources):
        table = {"He go home.": ["He goes home.", "He went home.", "He goes home."],
                 "I am fine.": ["I am fine.", "I'm fine."]}
        return [table.get(s, []) for s in sources]

    def score(self, sources, targets):
        return [(-float(len(t)), len(t.split())) for t in targets]


def test_run_end_to_end(tmp_path):
    rows = [
        {"essay_id": "e1", "sent_id": "e1-000", "source_text": "He go home.", "gold_text": "He went home."},
        {"essay_id": "e1", "sent_id": "e1-001", "source_text": "I am fine.", "gold_text": "I am fine."},
        {"essay_id": "e2", "sent_id": "e2-000", "source_text": "Too long.", "gold_text": "Too long."},
    ]
    diag = run(rows, FakeGen(), "tune", cand_dir=tmp_path / "c", hyp_dir=tmp_path / "h")
    top1 = (tmp_path / "h" / "t5_top1.tune.txt").read_text(encoding="utf-8").splitlines()
    assert top1 == ["He goes home.", "I am fine.", "Too long."]
    lines = [json.loads(l) for l in (tmp_path / "c" / "t5.tune.jsonl").read_text(encoding="utf-8").splitlines()]
    assert set(lines[0]) == {"para_id", "sent_id", "source_text", "candidate_text", "gen_source",
                             "beam_rank", "seq_logp", "logp_tok", "pll_tok"}          # đúng schema I.3
    assert [l["candidate_text"] for l in lines if l["sent_id"] == "e1-000"] == ["He go home.", "He goes home.", "He went home."]
    assert all(l["logp_tok"] is not None for l in lines)
    assert diag["top1_exact_gold"] == 2 / 3          # câu 2 và 3 giữ nguyên = gold
    assert diag["oracle_exact_gold"] == 1.0          # câu 1 có "He went home." trong pool
    assert abs(diag["diverse_2plus_model_cands"] - 1 / 3) < 1e-9
    m = json.loads((tmp_path / "c" / "t5.tune.manifest.json").read_text(encoding="utf-8"))
    assert m["generator"]["model"] == "fake-t5"
