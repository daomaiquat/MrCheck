"""Independent beams, dependency-safe bounded pools and multi-reference oracle."""

from dataclasses import asdict

import pytest
import torch

from vi.spelling_e2e import acceptance as fixture
from vi.spelling_e2e.beam_branch import analyze_beam, content_flags, protected_names
from vi.spelling_e2e.bounded_pool import WholeBeam, build_bounded_pool, resize_shortlist
from vi.spelling_e2e.build_pools import generate_sentence
from vi.spelling_e2e.edit_ops import EditGroup, EditOp, apply_edits, beam_alignment
from vi.spelling_e2e.measure_pool import SentenceOracle, measure_pool


def decoded(*texts):
    return {"skip_reason": None, "beams": [
        {"text": text, "raw_text": text, "rank": rank, "hits_generation_limit": False}
        for rank, text in enumerate(texts)
    ]}


@pytest.mark.parametrize("source,target", [
    ("Tôi đi học.", "Tôi đi học!"),
    ("  Tôi  đi\thọc . ", "Tôi đi học."),
    ("", "Xin chào!"), ("a,b", "a, b!"),
    ("Tôi đi học.", "Tôi đi học rất vui."),
    ("a a b", "a b"), ("Tôi ăn cơm rồi.", "Tôi rồi ăn cơm."),
    ("Tôi đi học.", "Tôi đi học."),
])
def test_alignment_preserves_punctuation_spacing_and_raw_offsets(source, target):
    groups, _ = beam_alignment(0, source, target)
    assert apply_edits(source, [e for g in groups for e in g.edits]) == target
    for group in groups:
        for edit in group.edits:
            assert source[edit.start:edit.end] == edit.before


def test_ambiguous_alignment_and_word_moves_stay_atomic():
    groups, ambiguous = beam_alignment(0, "a a b", "a b")
    assert ambiguous and len(groups) == 1
    groups, _ = beam_alignment(0, "Tôi ăn cơm rồi.", "Tôi rồi ăn cơm.")
    assert len(groups) == 1


def test_empty_detector_still_has_bmd_edits_and_full_beams():
    source = "Tôi đi hoc."
    row = {"para_id": "x", "sent_idx": 0, "text": source}
    trace = generate_sentence(row, [], decoded(source, "Tôi đi học."))
    assert len(trace["beams"]) == 2
    assert any(c["text"] == "Tôi đi học." for c in trace["pool8"]["shortlist"])


def test_bad_full_beam_supplies_local_edit_but_compositions_are_rechecked():
    text = fixture.SENT_2
    local = [{"p_span": 1.0, "start": 25, "end": 29,
              "rule_copy_mlm": [asdict(EditOp(1, 25, 29, "hoạc", "hoạch", ("copy",))) ]}]
    trace = generate_sentence({"para_id": "fixture", "sent_idx": 1, "text": text}, local,
                              decoded(fixture.B1_TEXT, fixture.B2_TEXT))
    assert "time_phrase_lost" in trace["beams"][1]["content_flags"]
    assert fixture.B2_TEXT in {c["text"] for c in trace["pool8"]["before_filter"]}
    assert fixture.B2_TEXT not in {c["text"] for c in trace["pool8"]["shortlist"]}
    c3 = next(c for c in trace["pool8"]["shortlist"] if c["text"] == fixture.C3_TEXT)
    assert len(c3["edits"]) == 2
    assert set(c3["sources"]) == {"bmd1905", "copy"}
    assert not any("Ngày mai, Nhóm" in c["text"] for c in trace["pool8"]["before_filter"])


def test_content_guards_numbers_names_symbols_time_and_tail():
    source = "Ngày mai, Nguyễn Văn An sẽ gửi 25% báo cáo đầy đủ."
    flags = content_flags(source, "Ông gửi báo cáo.")
    assert {"time_phrase_lost", "number_changed", "symbol_changed", "name_lost", "tail_lost"} <= set(flags)


def test_search_more_than_twelve_groups_is_bounded_and_keeps_c0():
    source = " ".join(f"t{i}" for i in range(25)) + "."
    groups = []
    for i in range(25):
        start = source.index(f"t{i}")
        groups.append(EditGroup((EditOp(0, start, start + len(f"t{i}"), f"t{i}", f"v{i}", ("rule",)),)))
    result = build_bounded_pool(0, source, groups)
    assert len(result.shortlist) <= 8 and result.shortlist[0].candidate_id == "C0"
    assert result.shortlist[0].text == source
    assert result.search_pruned > 0
    assert any("recombined" in c.origins for c in result.shortlist)
    assert [asdict(c) for c in result.shortlist] == [asdict(c) for c in build_bounded_pool(0, source, list(reversed(groups))).shortlist]


def test_competing_inserts_and_dependency_groups_never_mix_illegally():
    source = "a b c."
    a = EditOp(0, 1, 1, "", " x", ("bmd1905",))
    b = EditOp(0, 1, 1, "", " y", ("bmd1905",))
    c = EditOp(0, 4, 5, "c", "d", ("copy",))
    result = build_bounded_pool(0, source, [EditGroup((a, c)), EditGroup((b,))])
    for candidate in result.before_filter:
        keys = {e.key for e in candidate.edits}
        assert not {a.key, b.key} <= keys
        if a.key in keys:
            assert c.key in keys


def test_reserves_composition_and_merges_full_beam_paths_before_cut():
    source = "a b c."
    groups = [EditGroup((EditOp(0, 0, 1, "a", "x", ("rule",)),)),
              EditGroup((EditOp(0, 2, 3, "b", "y", ("copy",)),))]
    whole = [WholeBeam("x b c.", groups[0].edits, i) for i in range(3)]
    result = build_bounded_pool(0, source, groups, whole, top_k=2)
    assert result.shortlist[0].text == source
    assert "recombined" in result.shortlist[1].origins
    first = next(c for c in result.before_filter if c.text == "x b c.")
    assert {"bmd1905:0", "bmd1905:1", "bmd1905:2"} <= set(first.origins)
    assert len([c for c in result.before_filter if c.text == "x b c."]) == 1


def test_generation_limit_cannot_be_reintroduced_by_composition():
    source = "Tôi đi học rồi."
    trace = generate_sentence({"para_id": "x", "sent_idx": 0, "text": source}, [], {
        "skip_reason": None, "beams": [{"rank": 0, "text": "Tôi đi học.", "hits_generation_limit": True}]
    })
    assert trace["pool8"]["shortlist"][0]["text"] == source
    assert len(trace["pool8"]["shortlist"]) == 1


def test_slot_oracle_accepts_empty_alternative_and_requires_same_sentence():
    gold = {"para_id": "x", "sent_idx": 0, "text": "a x y.", "target": "a b c.",
            "noise_slots": [{"pos": [2, 3], "gold": "b", "gold_alts": [""]},
                            {"pos": [4, 6], "gold": "c."}]}
    oracle = SentenceOracle(gold)
    assert oracle.score("a c.")[1]
    assert not oracle.score("a b y.")[1]
    assert not oracle.score("a x c.")[1]
    assert oracle.score("a b y.")[0] | oracle.score("a x c.")[0] == {0, 1}


def test_oracle_reports_new_whole_answer_after_composition_and_bmd_outside_detector():
    source = "a x y."
    local = [{"p_span": 1.0, "start": 2, "end": 3, "rule_copy_mlm": [
        asdict(EditOp(0, 2, 3, "x", "b", ("rule",))) ]}]
    trace = generate_sentence({"para_id": "x", "sent_idx": 0, "text": source}, local, decoded("a x c."))
    gold = {"para_id": "x", "sent_idx": 0, "text": source, "target": "a b c.",
            "edits": [{"start": 2, "end": 3, "replacement": "b"}, {"start": 4, "end": 5, "replacement": "c"}],
            "noise_slots": [{"pos": [2, 3], "gold": "b"}, {"pos": [4, 6], "gold": "c."}]}
    report = measure_pool([gold], [trace])
    assert report["counts"]["new_exact_after_composition"] == 1
    assert report["counts"]["only_bmd_primary_edits_outside_detector"] == 1
    assert report["slot_coverage"]["rule"]["hits"] == 1
    assert report["slot_coverage"]["bmd1905"]["hits"] == 1


def test_generation_trace_counts_actual_tokens_and_skips_long_input():
    from types import SimpleNamespace
    from vi.candidate_generators.bmd1905_generator import Bmd1905Generator
    class Tokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": torch.ones((1, 513 if text == "long" else 4), dtype=torch.long)}
        def batch_decode(self, outputs, **kwargs):
            return ["Tôi đi học.", "Tôi đi"]
    class Model:
        generation_config = SimpleNamespace(eos_token_id=2)
        def generate(self, **kwargs):
            return torch.tensor([[2, 5, 2, 1], [2, 5, 6, 7]])
    generator = Bmd1905Generator.__new__(Bmd1905Generator)
    generator.tokenizer, generator.model, generator.torch = Tokenizer(), Model(), torch
    generator.device, generator.revision = "cpu", "fixed"
    generator.num_beams, generator.k, generator.max_new_tokens = 4, 2, 3
    trace = generator.generate_with_trace("Tôi đi học.")
    assert trace["beams"][0]["generated_tokens"] == 2
    assert trace["beams"][0]["ended_with_eos"]
    assert trace["beams"][1]["hits_generation_limit"]
    generator.max_new_tokens = 2
    assert generator.generate_with_trace("Tôi đi học.")["beams"][0]["hits_generation_limit"]
    assert generator.generate_with_trace("long")["skip_reason"]
    with pytest.raises(ValueError, match="512"):
        generator.generate("long")


def test_ranking_does_not_reward_adding_unrelated_edits():
    source = "a b c."
    correct = EditOp(0, 0, 1, "a", "x", ("rule", "mlm", "bmd1905"))
    noise = EditOp(0, 2, 3, "b", "z", ("rule",))
    result = build_bounded_pool(0, source, [EditGroup((correct,)), EditGroup((noise,))])
    single = next(c for c in result.before_filter if c.text == "x b c.")
    combined = next(c for c in result.before_filter if c.text == "x z c.")
    assert single.score > combined.score


def test_vietnamese_lowercase_is_not_treated_as_a_name():
    source = "Khiếu nại về việc chưa sử đụng được dịch vụ 24 đơn, chiếm 9,20%."
    assert protected_names(source) == []
    assert content_flags(source, source.replace("đụng", "dụng")) == ()


@pytest.mark.parametrize("source,candidate", [
    ("Hà Nội có nhiều hồ.", "Có nhiều hồ."),
    ("Tôi gặp An.", "Tôi gặp Lan."),
    ("API đang chạy.", "Đang chạy."),
    ("Tôi gặp Nguyễn Văn An.", "Tôi gặp Nguyễn An."),
])
def test_unicode_name_guard_keeps_real_names_and_word_boundaries(source, candidate):
    assert "name_lost" in content_flags(source, candidate)


def test_name_comparison_normalizes_nfd_without_changing_offsets():
    import unicodedata
    source = "Tôi gặp Nguyễn Văn An."
    assert content_flags(unicodedata.normalize("NFD", source), source) == ()


def test_spelling_prior_ranks_tone_repair_above_spacing_and_case_noise():
    text = "Tôi hoc bài."
    start = text.index("hoc")
    variants = ("học", "h oc", "HOC")
    groups = [EditGroup((EditOp(0, start, start + 3, "hoc", value, ("rule",)),)) for value in variants]
    ranks = {(0, *group.edits[0].key): rank for group, rank in zip(groups, (5, 0, 1))}
    result = build_bounded_pool(0, text, groups, ranks=ranks)
    assert result.after_filter[1].text == "Tôi học bài."
    assert {c.text for c in result.before_filter} == {text, *(text.replace("hoc", value) for value in variants)}


def test_beams_from_one_family_do_not_count_as_independent_support():
    text = "a b c."
    def score(sources):
        edit = EditOp(0, 0, 1, "a", "x", sources)
        return build_bounded_pool(0, text, [EditGroup((edit,))]).after_filter[1].score
    assert score(("bmd1905:0", "bmd1905:1")) == score(("bmd1905",))
    assert score(("rule", "ngram", "confusion")) == score(("rule",))
    assert score(("rule", "bmd1905")) > score(("rule",))


def test_budget_comparison_reuses_identical_search_and_filtering():
    trace = generate_sentence({"para_id": "x", "sent_idx": 0, "text": "a x y."}, [], decoded("a b y.", "a x c."))
    for field in ("before_filter", "after_filter", "search_pruned"):
        assert trace["pool4"][field] == trace["pool8"][field] == trace["pool16"][field]
