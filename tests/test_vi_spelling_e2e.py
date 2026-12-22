"""Ca nghiệm thu bước 1 — docs/vi/ke_hoach_chinh_ta_end_to_end.md mục 1.

Detector giả chỉ thấy ``hoạc``; B1 chèn ``vào``; B2 trả câu đã viết lại đầu
câu; copy lấy ``kế hoạch`` từ câu trước. Test tái tạo C0–C3, chặn ứng viên
``"Ngày mai, Nhóm …"`` sinh từ hai thao tác phụ thuộc, và ghép lại trọn đoạn
khi bộ chọn giả trả ID.
"""
import pytest

from common.paragraph_merger import merge_sentence_spans
from common.sentence_splitter import split_sentences_with_spans
from vi.data import diff_text_to_slots
from vi.spelling_e2e import acceptance
from vi.spelling_e2e.acceptance import (
    B1_TEXT,
    B2_TEXT,
    C3_TEXT,
    EDIT_B2_HEAD,
    EDIT_HOAC_TO_HOACH,
    EDIT_INSERT_VAO,
)
from vi.spelling_e2e.edit_ops import EditOp, apply_edits, copy_candidates, extract_beam_edits
from vi.spelling_e2e.pool import select_candidate


def test_fixture_offsets_match_plan_table():
    # Bảng mục 1: thay [25,29) `hoạc`→`hoạch`; chèn `" vào"` tại [21,21)
    assert acceptance.SENT_2[25:29] == "hoạc"
    assert acceptance.SENT_2[18:21] == "dựa"
    assert acceptance.SENT_2[21] == " "
    assert acceptance.SENT_2[22:24] == "kế"
    assert len(split_sentences_with_spans(acceptance.PARAGRAPH)) == 3


def test_copy_branch_finds_hoach_in_previous_sentence():
    spans = split_sentences_with_spans(acceptance.PARAGRAPH)
    groups = copy_candidates(
        acceptance.PARAGRAPH, spans, 1, acceptance.fake_detector_flags(acceptance.SENT_2)
    )
    assert len(groups) == 1
    edit = groups[0].edits[0]
    assert (edit.sent_id, edit.start, edit.end) == (1, 25, 29)
    assert (edit.before, edit.replacement) == ("hoạc", "hoạch")
    assert edit.sources == ("copy",)
    (evidence,) = edit.evidence
    assert evidence.sent_id == 0
    # cụm có âm tiết neo `kế hoạch` nằm trọn ở câu trước
    assert acceptance.SENT_1[evidence.start:evidence.end] == "kế hoạch"


def test_b1_beam_yields_single_insert_edit():
    groups = extract_beam_edits(1, acceptance.SENT_2, B1_TEXT, "bmd1905")
    assert [edit.key for group in groups for edit in group.edits] == [EDIT_INSERT_VAO]
    insert = groups[0].edits[0]
    assert insert.before == ""
    assert insert.sources == ("bmd1905",)
    assert apply_edits(acceptance.SENT_2, groups[0].edits) == B1_TEXT


def test_b2_edits_rebuild_beam_and_keep_dependent_head_together():
    groups = extract_beam_edits(1, acceptance.SENT_2, B2_TEXT, "bmd1905")
    edits = [edit for group in groups for edit in group.edits]
    keys = {edit.key for edit in edits}
    # hai edit quanh `kế` là độc lập: chèn `vào` và thay `hoạc` riêng biệt
    assert keys == {EDIT_INSERT_VAO, EDIT_HOAC_TO_HOACH, *EDIT_B2_HEAD}
    # đưa `Nhóm` lên đầu câu đi cùng bỏ cụm `Ngày mai, `
    head = next(group for group in groups if len(group.edits) > 1)
    assert [edit.key for edit in head.edits] == list(EDIT_B2_HEAD)
    assert head.edits[0].before == "Ngày mai, "
    assert head.edits[1].before == "nhóm"
    # bộ edit dựng lại được đúng nguyên văn beam (mục 4)
    assert apply_edits(acceptance.SENT_2, edits) == B2_TEXT


def test_diff_text_to_slots_merges_across_ke_but_extractor_keeps_two_edits():
    # mục 4: hàm cũ gộp qua một token bằng nhau → một slot [22,29) duy nhất
    slots = diff_text_to_slots(
        acceptance.SENT_2, B2_TEXT, "spelling", "fix", "fixture"
    )
    assert any(slot.pos == [22, 29] and slot.gold == "vào kế hoạch" for slot in slots)
    # trích edit của kiến trúc mới giữ đúng hai edit quanh `kế`
    groups = extract_beam_edits(1, acceptance.SENT_2, B2_TEXT, "bmd1905")
    edits = [edit for group in groups for edit in group.edits]
    assert not any(edit.start <= 22 and edit.end >= 29 for edit in edits)


def test_pool_reproduces_c0_c1_c2_c3():
    _, _, pools = acceptance.build_fixture_pools()
    pool = pools[1]
    c0 = acceptance.find_candidate(pool, set())
    c1 = acceptance.find_candidate(pool, {EDIT_HOAC_TO_HOACH})
    c2 = acceptance.find_candidate(pool, {EDIT_INSERT_VAO})
    c3 = acceptance.find_candidate(pool, {EDIT_INSERT_VAO, EDIT_HOAC_TO_HOACH})
    assert c0.candidate_id == "C0"
    assert c0.text == acceptance.SENT_2
    assert c1.text == "Ngày mai, nhóm sẽ dựa kế hoạch để phân công công việc."
    assert c2.text == "Ngày mai, nhóm sẽ dựa vào kế hoạc để phân công công việc."
    assert c3.text == C3_TEXT
    assert len(c3.edits) == 2
    assert set(c3.sources) == {"bmd1905", "copy"}
    # chèn `" vào"` nội câu không sinh hai dấu cách (mục 8)
    assert "  " not in c2.text
    # cả bốn câu giữ được `Ngày mai,`
    for candidate in (c0, c1, c2, c3):
        assert candidate.text.startswith("Ngày mai, ")
        assert candidate.text[10:14] == "nhóm"


def test_pool_keeps_b2_full_beam_and_no_candidate_recombines_dependent_edits():
    _, _, pools = acceptance.build_fixture_pools()
    pool = pools[1]
    # beam B2 hợp lệ nằm trong pool, dựng từ đúng bộ edit của nó
    b2_candidate = next(c for c in pool if c.text == B2_TEXT)
    assert len(b2_candidate.edits) == 4
    assert apply_edits(acceptance.SENT_2, b2_candidate.edits) == B2_TEXT
    # không ứng viên nào ghép `Nhóm` viết hoa với `Ngày mai,` còn sót
    for candidate in pool:
        assert "Ngày mai, Nhóm" not in candidate.text
        if candidate.text.startswith("Ngày mai, "):
            assert candidate.text[10:14] == "nhóm"
    # 3 group độc lập → đủ 8 tổ hợp; hai câu còn lại chỉ có C0
    assert len(pool) == 8
    assert [len(pools[0]), len(pools[2])] == [1, 1]
    assert pools[0][0].candidate_id == pools[2][0].candidate_id == "C0"


def test_fake_selector_c3_rebuilds_paragraph_with_two_edits():
    spans, _, pools = acceptance.build_fixture_pools()
    c3 = acceptance.find_candidate(pools[1], {EDIT_INSERT_VAO, EDIT_HOAC_TO_HOACH})
    selection = [pools[0][0].candidate_id, c3.candidate_id, pools[2][0].candidate_id]
    chosen = [select_candidate(pool, candidate_id)
              for pool, candidate_id in zip(pools, selection)]
    assert len(chosen[1].edits) == 2
    assembled = merge_sentence_spans(
        acceptance.PARAGRAPH, spans, [candidate.text for candidate in chosen]
    )
    # đúng hai edit, hai câu lân cận và xuống dòng khớp nguyên văn
    assert assembled == f"{acceptance.SENT_1}\n{C3_TEXT}\n{acceptance.SENT_3}"
    assert assembled.split("\n")[0] == acceptance.SENT_1
    assert assembled.split("\n")[2] == acceptance.SENT_3


def test_fake_selector_c0_returns_input_unchanged():
    spans, _, pools = acceptance.build_fixture_pools()
    chosen = [select_candidate(pool, "C0") for pool in pools]
    assembled = merge_sentence_spans(
        acceptance.PARAGRAPH, spans, [candidate.text for candidate in chosen]
    )
    assert assembled == acceptance.PARAGRAPH


def test_select_candidate_rejects_id_outside_pool():
    _, _, pools = acceptance.build_fixture_pools()
    with pytest.raises(ValueError):
        select_candidate(pools[1], "C99")


def test_apply_edits_rejects_mismatched_before_and_competing_edits():
    with pytest.raises(ValueError, match="không khớp nguyên văn"):
        apply_edits(acceptance.SENT_2, [EditOp(1, 25, 29, "hoach", "hoạch")])
    overlapping = [
        EditOp(1, 22, 29, acceptance.SENT_2[22:29], "x"),
        EditOp(1, 25, 29, "hoạc", "hoạch"),
    ]
    with pytest.raises(ValueError, match="cạnh tranh"):
        apply_edits(acceptance.SENT_2, overlapping)
    competing_inserts = [
        EditOp(1, 21, 21, "", " vào"),
        EditOp(1, 21, 21, "", " ra"),
    ]
    with pytest.raises(ValueError, match="cạnh tranh"):
        apply_edits(acceptance.SENT_2, competing_inserts)
    duplicate = [
        EditOp(1, 25, 29, "hoạc", "hoạch"),
        EditOp(1, 25, 29, "hoạc", "hoạch"),
    ]
    with pytest.raises(ValueError, match="Trùng edit"):
        apply_edits(acceptance.SENT_2, duplicate)
    with pytest.raises(ValueError, match="ngoài câu"):
        apply_edits(acceptance.SENT_2, [EditOp(1, 40, 60, "", "x")])
