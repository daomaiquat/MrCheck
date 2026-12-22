"""Edit counts for Vietnamese dev pairs and VSEC slots."""

from collections import defaultdict
from difflib import SequenceMatcher

from vi.data.tokenization import tokenize, tokenize_with_offsets


def token_edits(source: list[str], target: list[str]) -> set[tuple[int, int, tuple[str, ...]]]:
    return {
        (i, j, tuple(target[k:l]))
        for op, i, j, k, l in SequenceMatcher(None, source, target, autojunk=False).get_opcodes()
        if op != "equal"
    }


def vsec_slots(record: dict, punct_mode: str) -> list[tuple[int, int, set[tuple[str, ...]]]]:
    """Project character offsets and all references onto the converter's tokens."""
    text = record["text"]
    spans = tokenize_with_offsets(text, punct_mode)
    result = []
    for slot in record["noise_slots"]:
        start, end = slot["pos"]
        touched = [i for i, (_, a, b) in enumerate(spans) if a < end and b > start]
        if not touched:
            raise ValueError(f"VSEC slot has no source token in {record['para_id']}: {slot['pos']}")
        left, right = touched[0], touched[-1] + 1
        prefix = text[spans[left][1]:start]
        suffix = text[end:spans[right - 1][2]]
        alternatives = [slot["gold"], *(slot.get("gold_alts") or [])]
        result.append((left, right, {tuple(tokenize(prefix + ref + suffix, punct_mode)) for ref in alternatives}))
    return result


def _edit_distance(source, target) -> int:
    row = list(range(len(target) + 1))
    for i, token in enumerate(source, 1):
        previous, row = row, [i]
        for j, value in enumerate(target, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (token != value)))
    return row[-1]


def _match_vsec_edits(source, predicted, slots) -> tuple[int, int, int, int]:
    """Return TP, FP, FN and the bitset of matched gold slots.

    Align by minimum token edit distance. For ties, prefer alignments matching
    more annotated slots. Count remaining token edits as false positives.
    """
    if predicted == source:
        return 0, 0, len(slots), 0

    gold_at = defaultdict(list)
    for index, (start, end, refs) in enumerate(slots):
        for ref in refs:
            distance = _edit_distance(source[start:end], ref)
            if distance:
                gold_at[start].append((end, ref, distance, 1 << index))

    n, m = len(source), len(predicted)
    scores = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(n, -1, -1):
        for j in range(m, -1, -1):
            if i == n and j == m:
                continue
            options = []
            if i < n:
                cost, correct, wrong, matched = scores[i + 1][j]
                options.append((cost + 1, correct, wrong + 1, matched))
            if j < m:
                cost, correct, wrong, matched = scores[i][j + 1]
                options.append((cost + 1, correct, wrong + 1, matched))
            if i < n and j < m:
                cost, correct, wrong, matched = scores[i + 1][j + 1]
                changed = int(source[i] != predicted[j])
                options.append((cost + changed, correct, wrong + changed, matched))
            for end, ref, distance, bit in gold_at.get(i, ()):
                stop = j + len(ref)
                if stop <= m and tuple(predicted[j:stop]) == ref:
                    cost, correct, wrong, matched = scores[end][stop]
                    options.append((cost + distance, correct - 1, wrong, matched | bit))
            scores[i][j] = min(options)
    _, negative_correct, wrong, matched = scores[0][0]
    correct = -negative_correct
    return correct, wrong, len(slots) - correct, matched


def score_vsec_edits(source: list[str], predicted: list[str], slots: list) -> tuple[int, int, int]:
    tp, fp, fn, _ = _match_vsec_edits(source, predicted, slots)
    return tp, fp, fn


def prf(tp: int, fp: int, fn: int) -> dict:
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
    }


class VsecScorer:
    """One scoring contract for both systems and both evaluation splits."""

    def __init__(self, records: list[dict], punct_mode: str = "keep"):
        self.sentences = [tuple(tokenize(row["text"], punct_mode)) for row in records]
        self.targets = [tuple(tokenize(row["target"], punct_mode)) for row in records]
        self.slots = [vsec_slots(row, punct_mode) for row in records]
        self._matches: dict[tuple[int, tuple[str, ...]], tuple[int, int, int, int]] = {}

    def score(self, predicted, seen_pairs=None) -> dict:
        tp = fp = fn = exact = changed = 0
        by_seen = {"seen": {"tp": 0, "gold_slots": 0}, "unseen": {"tp": 0, "gold_slots": 0}}
        for i, (candidate, source, target, slots) in enumerate(
            zip(predicted, self.sentences, self.targets, self.slots, strict=True)
        ):
            candidate = tuple(candidate)
            key = (i, candidate)
            if key not in self._matches:
                self._matches[key] = _match_vsec_edits(source, candidate, slots)
            correct, wrong, missed, matched = self._matches[key]
            tp, fp, fn = tp + correct, fp + wrong, fn + missed
            changed += candidate != source
            exact += candidate == target
            if seen_pairs is not None:
                for j, (start, end, refs) in enumerate(slots):
                    seen = any((source[start:end], ref) in seen_pairs for ref in refs)
                    group = by_seen["seen" if seen else "unseen"]
                    group["gold_slots"] += 1
                    group["tp"] += bool(matched & (1 << j))
        result = {**prf(tp, fp, fn), "n_changed": changed, "n_exact": exact, "n_sentences": len(self.sentences)}
        if seen_pairs is not None:
            for group in by_seen.values():
                group["recall"] = group["tp"] / max(group["gold_slots"], 1)
            result["recall_by_seen_pair"] = by_seen
        return result
