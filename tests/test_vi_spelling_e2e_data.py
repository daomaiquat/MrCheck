import pytest

from vi.spelling_e2e.edit_ops import apply_edits, copy_candidates
from vi.spelling_e2e.gold_alignment import align_edits, detector_labels, pair_edits
from vi.spelling_e2e.prepare_data import inference_row, prepare_pairs, wiki_partitions


def test_align_inside_vsec_slot_preserves_anchor_punctuation_and_empty_alt():
    row = {
        "para_id": "slot", "sent_idx": 0, "source": "vsec",
        "text": "Đoạn dựa kế hoạc.", "target": "Đoạn dựa vào kế hoạch.",
        "noise_slots": [{"pos": [9, 17], "gold": "vào kế hoạch.", "gold_alts": ["", "kế hoách."]}],
    }
    edits, [slot], _ = pair_edits(row)
    assert apply_edits(row["text"], edits) == row["target"]
    assert [(edit.before, edit.replacement) for edit in edits] == [("", "vào "), ("hoạc", "hoạch")]
    assert [ref["replacement"] for ref in slot["references"]] == ["vào kế hoạch.", "", "kế hoách."]
    assert slot["references"][1]["edits"][0]["replacement"] == ""
    labels, _, _ = detector_labels(row["text"], edits)
    assert labels["span_labels"] == ["O", "O", "O", "B", "O"]
    assert labels["gap_labels"] == [0, 0, 1, 0, 0, 0]


def test_detector_preserves_nfd_punctuation_and_both_edge_gaps():
    text = "  a\u0301.\t"
    target = "  Vì a\u0301. đó\t"
    edits, ambiguous = align_edits(text, target)
    assert not ambiguous
    assert apply_edits(text, edits) == target
    labels, _, _ = detector_labels(text, edits)
    assert labels["tokens"] == [("a\u0301", 2, 4), (".", 4, 5)]
    assert labels["span_labels"] == ["O", "O"]
    assert labels["gap_offsets"] == [[0, 2], [4, 4], [5, 6]]
    assert labels["gap_labels"] == [1, 0, 1]


def test_repeated_token_has_reproducible_ambiguous_alignment():
    text = "rồi rồi."
    edits, ambiguous = align_edits(text, "rồi.")
    assert ambiguous
    assert [edit.key for edit in edits] == [(3, 7, "")]
    assert apply_edits(text, edits) == "rồi."


@pytest.mark.parametrize("target", ["hai  từ", "hai từ"])
def test_unchanged_or_spacing_only_leaves_detector_labels_negative(target):
    text = "hai  từ"
    edits, _ = align_edits(text, target)
    assert apply_edits(text, edits) == target
    labels, _, _ = detector_labels(text, edits)
    assert labels["span_labels"] == ["O", "O"]
    assert labels["gap_labels"] == [0, 0, 0]


def test_failed_reconstruction_is_audited_and_excluded_from_labels():
    row = {
        "para_id": "bad", "sent_idx": 0, "source": "vsec",
        "text": "hoạc", "target": "hoạch", "noise_slots": [{"pos": [0, 4], "gold": "hoách"}],
    }
    records, audit = prepare_pairs([row], {})
    assert records == {"inputs": [], "detector": [], "gold": []}
    assert audit["reconstruction_failures"][0]["para_id"] == "bad"


def test_wiki_partitions_keep_all_four_variants_with_the_source_article():
    articles = ["wiki_1", "wiki_2", "wiki_3", "wiki_4"]
    origins = {"clean": "wiki_clean", "spell_A": "wiki_spell_A", "spell_B": "wiki_spell_B", "spell_C": "wiki_spell_C"}
    rows = [
        {"para_id": f"{article}_tune_0000_{variant}", "origin": origin, "text": "Hai tiếng."}
        for article in articles for variant, origin in origins.items()
    ]
    parts, audit = wiki_partitions(rows, {"seed": 42, "wiki_articles_by_split": {"tune": articles}})
    left, right = (audit[side]["article_ids"] for side in parts)
    assert set(left).isdisjoint(right)
    assert set(left + right) == set(articles)
    assert all(len(rows) == 8 for rows in parts.values())
    for summary in audit.values():
        assert summary["origins"] == {origin: 2 for origin in origins.values()}


def test_copy_from_inference_only_row_preserves_adjacent_punctuation():
    row = {
        "para_id": "select_example", "sent_idx": 0, "text": "Lập kế hoạch và đánh giá kế hoạc.",
        "target": "Lập kế hoạch và đánh giá kế hoạch.", "noise_slots": [{"gold": "hoạch."}],
    }
    model_input = inference_row(row)
    assert set(model_input) == {"para_id", "sent_idx", "text"}
    text = model_input["text"]
    start = text.rindex("hoạc")
    [group] = copy_candidates(text, [(0, len(text))], 0, [(start, start + len("hoạc"))])
    assert apply_edits(text, group.edits) == row["target"]
    [evidence] = group.edits[0].evidence
    assert text[evidence.start:evidence.end] == "kế hoạch"
