"""Measure detector positions and local oracle recall after generation."""

from bisect import bisect_left
from collections import Counter, defaultdict

from vi.spelling_e2e.detector import BIO, bio_spans

STAGES = ("rule", "rule_copy", "rule_copy_mlm")


def position_metrics(rows, predictions) -> dict:
    counts = {"span": Counter(), "gap": Counter()}
    for row, opened in zip(rows, predictions, strict=True):
        gold_span = {
            tuple((row["tokens"][i][1], row["tokens"][j - 1][2]))
            for i, j in bio_spans([BIO[label] for label in row["span_labels"]])
        }
        pred_span = {(p["start"], p["end"]) for p in opened if "p_span" in p}
        gold_gap = {i for i, label in enumerate(row["gap_labels"]) if label}
        pred_gap = {
            i for i, (a, b) in enumerate(row["gap_offsets"])
            if any(a <= p["position"] <= b for p in opened if "p_gap" in p)
        }
        for role, gold, predicted in (("span", gold_span, pred_span), ("gap", gold_gap, pred_gap)):
            counts[role].update(gold=len(gold), opened=len(predicted), matched=len(gold & predicted))
    metrics = {}
    for role, count in counts.items():
        gold, opened, matched = (count[key] for key in ("gold", "opened", "matched"))
        metrics[role] = {
            "gold": gold, "opened": opened, "matched": matched,
            "recall": matched / gold if gold else None,
            "precision": matched / opened if opened else None,
            "f1": 2 * matched / (gold + opened) if gold + opened else None,
            "opened_per_sentence": opened / max(len(rows), 1),
        }
    metrics["opened_positions_per_sentence"] = sum(
        metrics[role]["opened_per_sentence"] for role in ("span", "gap")
    )
    return metrics


def _variant(text: str, edit: dict) -> str:
    start, end = edit["start"], edit["end"]
    if not 0 <= start <= end <= len(text) or text[start:end] != edit["before"]:
        raise ValueError("Invalid edit offsets in local oracle")
    return text[:start] + edit["replacement"] + text[end:]


def _reference_variants(text: str, row: dict) -> dict:
    outcomes = defaultdict(set)
    for slot in row["aligned_slots"]:
        primary = slot["references"][0]["edits"]
        if len(primary) != 1:
            continue
        edit = primary[0]
        for ref in slot["references"][1:]:
            if ref["edits"]:
                variant = text
                for part in reversed(ref["edits"]):
                    variant = _variant(variant, part)
                outcomes[(edit["start"], edit["end"], edit["replacement"])].add(variant)
    return outcomes


def candidate_metrics(gold_rows, labels, predictions, ks) -> dict:
    by_kind = defaultdict(Counter)
    variants_at_position = {stage: 0 for stage in STAGES}
    total_positions = 0
    for row, labeled, opened in zip(gold_rows, labels, predictions, strict=True):
        text = row["text"]
        tokens = labeled["tokens"]
        total_positions += len(opened)
        ranked = [
            {stage: [_variant(text, edit) for edit in position[stage]] for stage in STAGES}
            for position in opened
        ]
        for options in ranked:
            for stage, variants in options.items():
                variants_at_position[stage] += len(variants)
        alternatives = _reference_variants(text, row)
        starts = [start for _, start, _ in tokens]
        for edit in row["edits"]:
            start, end, kind = (edit[key] for key in ("start", "end", "kind"))
            if kind == "spacing":
                continue
            counts = by_kind[kind]
            counts["gold"] += 1
            touched = [i for i, (_, a, b) in enumerate(tokens) if a < end and start < b]
            if touched:
                indices = [
                    i for i, p in enumerate(opened)
                    if "p_span" in p and p["token_start"] <= touched[0] and p["token_end"] > touched[-1]
                ]
            else:
                gap = bisect_left(starts, start)
                indices = [i for i, p in enumerate(opened) if p.get("gap_index") == gap]
            if not indices:
                counts["missed_detector"] += 1
                continue
            counts["opened"] += 1
            outcomes = {_variant(text, edit)} | alternatives[(start, end, edit["replacement"])]
            for stage in STAGES:
                for k in ks:
                    if any(outcomes.intersection(ranked[i][stage][:k]) for i in indices):
                        counts[f"{stage}@{k}"] += 1

    def summarize(counts):
        return {
            "gold_edits": counts["gold"],
            "opened_gold_edits": counts["opened"],
            "missed_at_detector": counts["missed_detector"],
            "conditional": {
                stage: {str(k): {
                    "hits": counts[f"{stage}@{k}"],
                    "recall": counts[f"{stage}@{k}"] / counts["opened"] if counts["opened"] else None,
                } for k in ks}
                for stage in STAGES
            },
        }

    total = Counter()
    for counts in by_kind.values():
        total.update(counts)
    return {
        "edits": summarize(total),
        "by_kind": {kind: summarize(counts) for kind, counts in sorted(by_kind.items())},
        "opened_positions": total_positions,
        "mean_candidates_per_open_position": {
            stage: variants_at_position[stage] / total_positions if total_positions else None for stage in STAGES
        },
    }
