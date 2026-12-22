"""Biểu diễn edit và áp edit của kiến trúc end-to-end (mục 1 và 4 của kế hoạch).

Quy ước offset: ``start``/``end`` là offset Python tính từ đầu **câu**; edit thay
chuỗi nguyên văn ``text[start:end]`` bằng ``replacement``, kể cả khoảng trắng cần
thêm/bớt — chèn ``" vào"`` tại ``[21,21)``, xóa ``"Ngày mai, "`` tại ``[0,10)``.
"""
from __future__ import annotations

import difflib
from collections.abc import Sequence
from dataclasses import dataclass

from vi.data.tokenization import tokenize_with_offsets

@dataclass(frozen=True)
class Evidence:
    """Vị trí đoạn trích làm bằng chứng, offset tính từ đầu câu ``sent_id``."""

    sent_id: int
    start: int
    end: int


@dataclass(frozen=True)
class EditOp:
    """Một edit tái sử dụng được trên câu gốc.

    ``before`` phải bằng đúng ``text[start:end]``; ``sources`` ghi họ nguồn đề
    xuất (hai beam cùng checkpoint tính là một họ nguồn, mục 5 của kế hoạch).
    """

    sent_id: int
    start: int
    end: int
    before: str
    replacement: str
    sources: tuple[str, ...] = ()
    evidence: tuple[Evidence, ...] = ()

    @property
    def key(self) -> tuple[int, int, str]:
        return (self.start, self.end, self.replacement)


@dataclass(frozen=True)
class EditGroup:
    """Đơn vị áp đồng thời: các edit phụ thuộc phải đi cùng nhau (mục 4)."""

    edits: tuple[EditOp, ...]

    @property
    def key(self) -> tuple[int, tuple[tuple[int, int, str], ...]]:
        return (self.edits[0].sent_id, tuple(sorted(edit.key for edit in self.edits)))

    @property
    def sources(self) -> tuple[str, ...]:
        ordered: list[str] = []
        for edit in self.edits:
            for source in edit.sources:
                if source not in ordered:
                    ordered.append(source)
        return tuple(ordered)


def edits_conflict(first: EditOp, second: EditOp) -> bool:
    """Hai edit cạnh tranh khi trùng nhau, cùng khe chèn hoặc chồng lấn span."""
    if first.key == second.key:
        return True
    if first.start == first.end == second.start == second.end:
        return True  # hai chuỗi chèn khác nhau tại cùng một khe (mục 5)
    return first.end > second.start and second.end > first.start


def apply_edits(sentence_text: str, edits: Sequence[EditOp]) -> str:
    """Áp các edit lên câu gốc, giữ nguyên phần văn bản ngoài các edit."""
    if not edits:
        return sentence_text
    ordered = sorted(edits, key=lambda edit: (edit.start, edit.end))
    seen: set[tuple[int, int, str]] = set()
    previous: EditOp | None = None
    for edit in ordered:
        if not 0 <= edit.start <= edit.end <= len(sentence_text):
            raise ValueError(f"Edit span [{edit.start},{edit.end}) ngoài câu")
        actual = sentence_text[edit.start:edit.end]
        if actual != edit.before:
            raise ValueError(
                f"edit.before không khớp nguyên văn: {edit.before!r} != {actual!r}"
            )
        if edit.key in seen:
            raise ValueError(f"Trùng edit tại [{edit.start},{edit.end})")
        seen.add(edit.key)
        if previous is not None and edits_conflict(previous, edit):
            raise ValueError(
                f"Hai edit cạnh tranh tại [{previous.start},{previous.end}) "
                f"và [{edit.start},{edit.end})"
            )
        previous = edit
    for edit in reversed(ordered):
        sentence_text = (
            sentence_text[:edit.start] + edit.replacement + sentence_text[edit.end:]
        )
    return sentence_text


def _is_case_only(before: str, replacement: str) -> bool:
    return before != replacement and before.lower() == replacement.lower()


def beam_alignment(
    sent_id: int, source_text: str, beam_text: str, source_label: str = "bmd1905"
) -> tuple[list[EditGroup], bool]:
    """Align syllables/punctuation, preserving verbatim whitespace and dependencies.

    Ambiguous minimum-cost alignments and moves stay atomic. A bad full beam
    can still contribute independent, reliably aligned local edits.
    """
    # Runtime import avoids the gold_alignment -> EditOp import cycle. No gold is read.
    from collections import Counter
    from vi.spelling_e2e.gold_alignment import _equal_tokens

    src = tokenize_with_offsets(source_text, "split")
    dst = tokenize_with_offsets(beam_text, "split")
    anchors, ambiguous = _equal_tokens(
        [t.lower() for t, _, _ in src], [t.lower() for t, _, _ in dst]
    )
    edits = []
    start = target_start = 0
    for i, j in [*anchors, (len(src), len(dst))]:
        end, next_start = src[i][1:] if i < len(src) else (len(source_text), len(source_text))
        target_end, next_target = dst[j][1:] if j < len(dst) else (len(beam_text), len(beam_text))
        left, right = start, end
        target_left, target_right = target_start, target_end
        while right > left and target_right > target_left:
            if source_text[right - 1] != beam_text[target_right - 1] or not source_text[right - 1].isspace():
                break
            right -= 1
            target_right -= 1
        while left < right and target_left < target_right:
            if source_text[left] != beam_text[target_left] or not source_text[left].isspace():
                break
            left += 1
            target_left += 1
        if source_text[left:right] != beam_text[target_left:target_right]:
            edits.append(EditOp(sent_id, left, right, source_text[left:right],
                                beam_text[target_left:target_right], (source_label,)))
        if i < len(src) and src[i][0] != dst[j][0]:
            edits.append(EditOp(sent_id, src[i][1], src[i][2], src[i][0], dst[j][0], (source_label,)))
        start, target_start = next_start, next_target

    content_edits = [e for e in edits if not _is_case_only(e.before, e.replacement)]
    removed = Counter(t.lower() for e in content_edits for t, _, _ in tokenize_with_offsets(e.before, "split"))
    added = Counter(t.lower() for e in content_edits for t, _, _ in tokenize_with_offsets(e.replacement, "split"))
    moved = bool(removed & added)
    if ambiguous or moved:
        groups = [EditGroup(tuple(edits))] if edits else []
    else:
        groups = []
        for edit in edits:
            # Case/punctuation next to a changed prefix is dependent on that prefix.
            dependent = _is_case_only(edit.before, edit.replacement) or (
                not any(c.isalnum() for c in edit.before + edit.replacement)
            )
            if dependent and groups and groups[-1].edits[-1].end == edit.start:
                previous = groups.pop()
                groups.append(EditGroup(previous.edits + (edit,)))
            else:
                groups.append(EditGroup((edit,)))
    if apply_edits(source_text, [e for g in groups for e in g.edits]) != beam_text:
        raise ValueError("Beam alignment does not reconstruct normalized beam")
    return groups, ambiguous


def extract_beam_edits(
    sent_id: int, source_text: str, beam_text: str, source_label: str
) -> list[EditGroup]:
    return beam_alignment(sent_id, source_text, beam_text, source_label)[0]


def paragraph_ids_for_spans(text: str, spans: Sequence[Sequence[int]]) -> list[int]:
    """Blank lines separate paragraphs. A wrapped line stays in the same paragraph."""
    ids = []
    block = 0
    for index, (start, _) in enumerate(spans):
        if index:
            gap = text[spans[index - 1][1]:start].replace("\r\n", "\n").replace("\r", "\n")
            if gap.count("\n") >= 2:
                block += 1
        ids.append(block)
    return ids


def copy_candidates(
    paragraph_text: str,
    sent_spans: Sequence[Sequence[int]],
    sent_id: int,
    flagged_spans: Sequence[Sequence[float]],
    source_label: str = "copy",
    min_similarity: float = 0.7,
) -> list[EditGroup]:
    """Nhánh copy: tìm cụm có âm tiết neo khớp quanh vị trí đang xét.

    Với mỗi span nghi lỗi một token, lấy âm tiết neo ngay trước span rồi quét
    các câu của đoạn tìm cụm ``<neo> <từ>`` tương tự từ sai; bỏ chính vị trí
    đang xét và cụm trùng từ sai (mục 3.4). ``Evidence`` lưu vị trí cụm trích
    được, kể cả trong chính câu đó. shortcut: chỉ hỗ trợ span trọn một token;
    nâng cấp khi detector thật trả span đa token.
    """
    start_, end_ = sent_spans[sent_id][0], sent_spans[sent_id][1]
    sentence_text = paragraph_text[start_:end_]
    blocks = paragraph_ids_for_spans(paragraph_text, sent_spans)
    tokens = {
        index: tokenize_with_offsets(paragraph_text[s:e], "split")
        for index, (s, e) in enumerate(sent_spans)
        if blocks[index] == blocks[sent_id]
    }

    edits: dict[tuple[int, int, str], EditOp] = {}
    for flag in flagged_spans:
        span_start, span_end = int(flag[0]), int(flag[1])
        wrong = sentence_text[span_start:span_end]
        if (wrong, span_start, span_end) not in tokens[sent_id]:
            continue
        anchor = next(
            (
                token
                for token, start, end in reversed(tokens[sent_id])
                if end <= span_start and sentence_text[end:span_start].strip() == ""
            ),
            None,
        )
        if anchor is None:
            continue
        for other_id, other_tokens in tokens.items():
            for index in range(len(other_tokens) - 1):
                token, token_start, _ = other_tokens[index]
                candidate, _, candidate_end = other_tokens[index + 1]
                if token != anchor:
                    continue
                if candidate == wrong:
                    continue  # loại chính vị trí đang xét và mọi cụm trùng từ sai
                if difflib.SequenceMatcher(None, wrong, candidate).ratio() < min_similarity:
                    continue
                evidence = Evidence(other_id, token_start, candidate_end)
                key = (span_start, span_end, candidate)
                current = edits.get(key)
                if current is None:
                    edits[key] = EditOp(
                        sent_id,
                        span_start,
                        span_end,
                        wrong,
                        candidate,
                        (source_label,),
                        (evidence,),
                    )
                elif evidence not in current.evidence:
                    edits[key] = EditOp(
                        sent_id,
                        span_start,
                        span_end,
                        wrong,
                        candidate,
                        current.sources,
                        current.evidence + (evidence,),
                    )
    return [EditGroup((edit,)) for _, edit in sorted(edits.items())]
