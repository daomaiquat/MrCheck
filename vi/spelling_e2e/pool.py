"""Pool ứng viên mức câu: C0, tổ hợp group không cạnh tranh và tra ID.

Mục 1 và mục 5 của docs/vi/ke_hoach_chinh_ta_end_to_end.md. Khác
``common/candidate_pool.py`` (pool theo câu sinh sẵn), pool này ghép câu từ edit
nên ứng viên luôn mang theo đúng bộ edit đã lưu.
"""
from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, replace

from vi.spelling_e2e.edit_ops import EditGroup, EditOp, apply_edits, edits_conflict

MAX_GROUPS = 12  # shortcut: trên ngưỡng này cần beam search của mục 5


@dataclass(frozen=True)
class PoolCandidate:
    """Một câu ứng viên của pool, dựng được từ ``edits`` trên câu gốc."""

    candidate_id: str
    sent_id: int
    text: str
    edits: tuple[EditOp, ...]
    sources: tuple[str, ...]
    group_keys: tuple[tuple, ...]  # dấu vết các đường tạo ra câu này
    score: float = 0.0
    origins: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()


def _union(*sequences) -> tuple:
    ordered = []
    for sequence in sequences:
        for item in sequence:
            if item not in ordered:
                ordered.append(item)
    return tuple(ordered)


def merge_groups(groups: Sequence[EditGroup]) -> list[EditGroup]:
    """Gộp các group cùng tập edit, hợp nhất sources và evidence."""
    # Merge per-edit evidence without discarding alternative dependency paths.
    by_edit = {}
    for group in groups:
        if not group.edits:
            raise ValueError("Empty edit group")
        if len({e.sent_id for e in group.edits}) != 1:
            raise ValueError("Mixed sentences in edit group")
        for edit in group.edits:
            key = (edit.sent_id, *edit.key)
            kept = by_edit.get(key, edit)
            if kept.before != edit.before:
                raise ValueError("Conflicting before for the same edit")
            by_edit[key] = replace(edit, sources=_union(kept.sources, edit.sources),
                                   evidence=_union(kept.evidence, edit.evidence))
    groups = [EditGroup(tuple(by_edit[(e.sent_id, *e.key)] for e in g.edits)) for g in groups]
    merged: dict[tuple, EditGroup] = {}
    for group in groups:
        key = group.key
        current = merged.get(key)
        if current is None:
            merged[key] = EditGroup(
                tuple(sorted(group.edits, key=lambda edit: edit.key))
            )
            continue
        edits = tuple(
            EditOp(
                edit.sent_id,
                edit.start,
                edit.end,
                edit.before,
                edit.replacement,
                _union(kept.sources, edit.sources),
                _union(kept.evidence, edit.evidence),
            )
            for kept, edit in zip(
                current.edits, sorted(group.edits, key=lambda edit: edit.key)
            )
        )
        merged[key] = EditGroup(edits)
    return [merged[key] for key in sorted(merged)]


def build_sentence_pool(
    sent_id: int,
    source_text: str,
    groups: Sequence[EditGroup],
    max_groups: int = MAX_GROUPS,
) -> list[PoolCandidate]:
    """C0 + mọi tổ hợp group áp đồng thời được lên câu gốc.

    Hai phương án thay cùng span hoặc hai chuỗi chèn khác nhau tại cùng một khe
    là cạnh tranh nên không vào cùng một ứng viên; các edit phụ thuộc đi cùng
    nhau trong một group. Câu trùng văn bản được gộp, giữ dấu vết cả hai đường.
    ID gán ổn định sau khi sắp; C0 luôn là câu gốc không edit.
    """
    merged = merge_groups(groups)
    if len(merged) > max_groups:
        raise ValueError(
            f"{len(merged)} nhóm edit vượt giới hạn {max_groups}; "
            "cần beam search của mục 5"
        )
    candidates: dict[str, dict] = {}
    for size in range(len(merged) + 1):
        for combo in itertools.combinations(merged, size):
            edits = tuple(
                sorted(
                    (edit for group in combo for edit in group.edits),
                    key=lambda edit: edit.key,
                )
            )
            if any(
                edits_conflict(first, second)
                for first, second in itertools.combinations(edits, 2)
            ):
                continue
            text = apply_edits(source_text, edits)
            entry = candidates.get(text)
            path = tuple(group.key for group in combo)
            if entry is None:
                candidates[text] = {"edits": edits, "paths": (path,)}
                continue
            entry["paths"] = entry["paths"] + (path,)
            if len(edits) < len(entry["edits"]):
                entry["edits"] = edits
    ordered = sorted(
        candidates.items(),
        key=lambda item: (
            len(item[1]["edits"]),
            tuple(edit.key for edit in item[1]["edits"]),
        ),
    )
    pool = [
        PoolCandidate(
            candidate_id=f"C{index}",
            sent_id=sent_id,
            text=text,
            edits=entry["edits"],
            sources=_union(*(edit.sources for edit in entry["edits"])),
            group_keys=entry["paths"],
        )
        for index, (text, entry) in enumerate(ordered)
    ]
    if not pool or pool[0].edits:
        raise ValueError("Pool phải luôn có C0 là câu gốc không edit")
    return pool


def select_candidate(
    pool: Sequence[PoolCandidate], candidate_id: str
) -> PoolCandidate:
    """Tra ứng viên theo ID; ID ngoài pool là lỗi hợp đồng (fallback thuộc mục 6)."""
    for candidate in pool:
        if candidate.candidate_id == candidate_id:
            return candidate
    raise ValueError(f"ID {candidate_id!r} không thuộc pool câu")
