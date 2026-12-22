"""Align supervised spelling pairs on verbatim character offsets."""

from __future__ import annotations

from bisect import bisect_left

from vi.data.tokenization import tokenize_with_offsets
from vi.data.spelling_pairs import rebuild_clean_text
from vi.spelling_e2e.edit_ops import EditOp, apply_edits


def _equal_tokens(source: list[str], target: list[str]) -> tuple[list[tuple[int, int]], bool]:
    """Find equal-token anchors on a minimum-edit path. Flag optimal ties."""
    n, m = len(source), len(target)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    cost[n] = list(range(m, -1, -1))
    for i in range(n - 1, -1, -1):
        cost[i][m] = n - i
        for j in range(m - 1, -1, -1):
            cost[i][j] = min(
                cost[i + 1][j + 1] + (source[i] != target[j]),
                cost[i + 1][j] + 1,
                cost[i][j + 1] + 1,
            )

    anchors = []
    ambiguous = False
    i = j = 0
    while i < n and j < m:
        equal = source[i] == target[j]
        best = cost[i][j]
        diagonal = best == cost[i + 1][j + 1] + (not equal)
        delete = best == cost[i + 1][j] + 1
        insert = best == cost[i][j + 1] + 1
        ambiguous |= diagonal + delete + insert > 1
        if diagonal:
            if equal:
                anchors.append((i, j))
            i += 1
            j += 1
        elif delete:
            i += 1
        else:
            j += 1
    return anchors, ambiguous


def align_edits(
    source: str, target: str, sent_id: int = 0, offset: int = 0
) -> tuple[list[EditOp], bool]:
    """Keep punctuation anchors and preserve original whitespace in each edit."""
    if source == target:
        return [], False
    src = tokenize_with_offsets(source, "split")
    dst = tokenize_with_offsets(target, "split")
    anchors, ambiguous = _equal_tokens([t for t, _, _ in src], [t for t, _, _ in dst])
    edits = []
    start = target_start = 0
    for i, j in [*anchors, (len(src), len(dst))]:
        end, next_start = src[i][1:] if i < len(src) else (len(source), len(source))
        target_end, next_target = dst[j][1:] if j < len(dst) else (len(target), len(target))
        if source[start:end] != target[target_start:target_end]:
            # Trim shared whitespace only. Tokens stay whole, except at an annotated slot boundary.
            while end > start and target_end > target_start:
                if source[end - 1] != target[target_end - 1] or not source[end - 1].isspace():
                    break
                end -= 1
                target_end -= 1
            while start < end and target_start < target_end:
                if source[start] != target[target_start] or not source[start].isspace():
                    break
                start += 1
                target_start += 1
            edits.append(EditOp(
                sent_id, start + offset, end + offset, source[start:end], target[target_start:target_end]
            ))
        start, target_start = next_start, next_target
    return edits, ambiguous


def edit_kind(edit: EditOp) -> str:
    before, after = edit.before.split(), edit.replacement.split()
    if not before and not after:
        return "spacing"
    if not before:
        return "insert"
    if not after:
        return "delete"
    if "".join(before) == "".join(after) and len(before) != len(after):
        return "join" if len(before) > len(after) else "split"
    return "replace"


def edit_record(edit: EditOp) -> dict:
    return {
        "start": edit.start, "end": edit.end, "before": edit.before,
        "replacement": edit.replacement, "kind": edit_kind(edit),
    }


def pair_edits(row: dict) -> tuple[list[EditOp], list[dict], bool]:
    """Use the primary reference for detector supervision and retain every slot alternative."""
    text, target = row["text"], row["target"]
    sent_id = row.get("sent_idx", 0)
    slots = row.get("noise_slots")
    if slots is None:
        if row["source"] == "vsec":
            raise ValueError("VSEC row is missing noise_slots")
        edits, ambiguous = align_edits(text, target, sent_id)
        return edits, [], ambiguous

    if rebuild_clean_text(text, slots) != target:
        raise ValueError("Primary noise_slots do not reconstruct target")
    edits, aligned_slots = [], []
    for slot in slots:
        start, end = slot["pos"]
        before = text[start:end]
        references = []
        for reference in [slot["gold"], *(slot.get("gold_alts") or [])]:
            local_edits, ambiguous = align_edits(before, reference, sent_id, start)
            local = [
                EditOp(sent_id, edit.start - start, edit.end - start, edit.before, edit.replacement)
                for edit in local_edits
            ]
            if apply_edits(before, local) != reference:
                raise ValueError(f"Aligned reference does not reconstruct slot {slot['pos']}")
            if not references:
                edits.extend(local_edits)
            references.append({
                "replacement": reference, "ambiguous": ambiguous,
                "edits": [edit_record(edit) for edit in local_edits],
            })
        aligned_slots.append({"pos": slot["pos"], "references": references})
    return edits, aligned_slots, any(
        ref["ambiguous"] for slot in aligned_slots for ref in slot["references"]
    )


def detector_labels(text: str, edits: list[EditOp]) -> tuple[dict, dict[str, set[int]], dict[str, set[int]]]:
    """Project edits to BIO spans and N+1 gaps, including edge whitespace."""
    tokens = tokenize_with_offsets(text, "split")
    starts = [start for _, start, _ in tokens]
    intervals = []
    span_by_kind: dict[str, set[int]] = {}
    gap_by_kind: dict[str, set[int]] = {}
    for edit in edits:
        kind = edit_kind(edit)
        if kind == "spacing":
            continue  # A whitespace-only repair does not indicate a missing token.
        touched = [
            i for i, (_, start, end) in enumerate(tokens) if start < edit.end and end > edit.start
        ]
        if touched:
            intervals.append((touched[0], touched[-1] + 1))
            span_by_kind.setdefault(kind, set()).update(touched)
        else:
            gap = bisect_left(starts, edit.start)
            gap_by_kind.setdefault(kind, set()).add(gap)

    merged: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if merged and start < merged[-1][1]:
            start, old_end = merged.pop()
            end = max(end, old_end)
        merged.append((start, end))
    span_labels = ["O"] * len(tokens)
    for start, end in merged:
        span_labels[start:end] = ["B"] + ["I"] * (end - start - 1)

    gap_offsets = [
        [tokens[i - 1][2] if i else 0, starts[i] if i < len(tokens) else len(text)]
        for i in range(len(tokens) + 1)
    ]
    positive_gaps = set().union(*gap_by_kind.values())
    return {
        "tokens": tokens, "span_labels": span_labels, "gap_offsets": gap_offsets,
        "gap_labels": [int(i in positive_gaps) for i in range(len(gap_offsets))],
    }, span_by_kind, gap_by_kind
