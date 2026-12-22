"""Ca nghiệm thu mục 1 — pool và áp edit chạy qua detector, beam và copy giả lập.

Detector giả chỉ thấy ``hoạc``; B1 chèn ``vào``; B2 trả ``"Nhóm sẽ dựa vào kế
hoạch để phân công công việc."``; nhánh copy tìm ``kế hoạch`` ở câu trước. Tất
cả đi qua đúng hàm tách câu, copy, trích beam, dựng pool và áp edit của suy
luận. Lượt A của mục 7 và lượt chạy lại với mô hình thật cuối dự án nạp lại
module này và thay các thành phần giả bằng thành phần thật.
"""
from __future__ import annotations

from collections.abc import Sequence

from common.sentence_splitter import split_sentences_with_spans
from vi.spelling_e2e.edit_ops import copy_candidates, extract_beam_edits
from vi.spelling_e2e.pool import PoolCandidate, build_sentence_pool

SENT_1 = "Nhóm đã thống nhất kế hoạch kiểm thử API."
SENT_2 = "Ngày mai, nhóm sẽ dựa kế hoạc để phân công công việc."
SENT_3 = "Trưởng nhóm sẽ gửi lịch làm việc sau cuộc họp."
PARAGRAPH = f"{SENT_1}\n{SENT_2}\n{SENT_3}"

B1_TEXT = "Ngày mai, nhóm sẽ dựa vào kế hoạc để phân công công việc."
B2_TEXT = "Nhóm sẽ dựa vào kế hoạch để phân công công việc."
C3_TEXT = "Ngày mai, nhóm sẽ dựa vào kế hoạch để phân công công việc."

# Tên edit của bảng fixture mục 1; ID thực tế trong pool có thể khác thứ hạng.
EDIT_HOAC_TO_HOACH = (25, 29, "hoạch")
EDIT_INSERT_VAO = (21, 21, " vào")
EDIT_B2_HEAD = ((0, 10, ""), (10, 14, "Nhóm"))


def fake_detector_flags(sentence_text: str) -> list[tuple[int, int, float]]:
    """Detector giả: chỉ thấy ``hoạc``, không thấy khe thiếu ``vào``."""
    assert sentence_text[25:29] == "hoạc"
    return [(25, 29, 0.98)]


def build_fixture_pools() -> tuple[
    list[list[int]], list[str], list[list[PoolCandidate]]
]:
    """Chạy fixture qua đúng hàm xây pool sẽ dùng trong suy luận."""
    spans = split_sentences_with_spans(PARAGRAPH)
    sent_texts = [PARAGRAPH[start:end] for start, end in spans]
    groups = [
        *copy_candidates(
            PARAGRAPH, spans, sent_id=1,
            flagged_spans=fake_detector_flags(sent_texts[1]),
        ),
        *extract_beam_edits(1, sent_texts[1], B1_TEXT, "bmd1905"),
        *extract_beam_edits(1, sent_texts[1], B2_TEXT, "bmd1905"),
    ]
    pools = [
        build_sentence_pool(sent_id, text, groups if sent_id == 1 else [])
        for sent_id, text in enumerate(sent_texts)
    ]
    return spans, sent_texts, pools


def find_candidate(
    pool: Sequence[PoolCandidate],
    edit_keys: set[tuple[int, int, str]],
) -> PoolCandidate:
    """Tra ứng viên theo tập edit — tên C1–C3 của fixture có thể khác ID thực tế."""
    for candidate in pool:
        if {edit.key for edit in candidate.edits} == edit_keys:
            return candidate
    raise ValueError(f"Không có ứng viên với tập edit {edit_keys}")
