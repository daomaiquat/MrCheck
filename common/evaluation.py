from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class EvaluationResult:
    sentence_count: int
    exact_matches: int
    exact_match_accuracy: float
    paragraphs_exact_match: bool
    changed_sentences: int
    correct_corrections: int
    incorrect_corrections: int
    missed_corrections: int
    correction_precision: float
    correction_recall: float
    correction_f05: float
    overcorrections: int
    overcorrection_rate: float


def _safe_divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def evaluate_selection(
    source: Mapping[int, str],
    predicted: Mapping[int, str],
    reference: Mapping[int, str],
) -> EvaluationResult:
    expected_ids = set(source)

    if set(predicted) != expected_ids:
        raise ValueError("Predicted sentence IDs do not match source")

    if set(reference) != expected_ids:
        raise ValueError("Reference sentence IDs do not match source")

    sentence_count = len(expected_ids)

    exact_matches = sum(
        predicted[sent_id] == reference[sent_id]
        for sent_id in expected_ids
    )

    changed_sentences = 0
    correct_corrections = 0
    incorrect_corrections = 0
    missed_corrections = 0
    overcorrections = 0

    for sent_id in expected_ids:
        original = source[sent_id]
        output = predicted[sent_id]
        gold = reference[sent_id]

        changed = output != original
        needs_correction = gold != original
        correct = output == gold

        if changed:
            changed_sentences += 1

        if needs_correction:
            if correct:
                correct_corrections += 1
            elif not changed:
                missed_corrections += 1
            else:
                incorrect_corrections += 1
        elif changed:
            overcorrections += 1

    precision = _safe_divide(
        correct_corrections,
        correct_corrections + incorrect_corrections + overcorrections,
    )

    recall = _safe_divide(
        correct_corrections,
        correct_corrections + missed_corrections + incorrect_corrections,
    )

    beta_squared = 0.25
    f05 = (
        (1 + beta_squared) * precision * recall
        / (beta_squared * precision + recall)
        if precision + recall
        else 0.0
    )

    return EvaluationResult(
        sentence_count=sentence_count,
        exact_matches=exact_matches,
        exact_match_accuracy=_safe_divide(exact_matches, sentence_count),
        paragraphs_exact_match=sentence_count > 0 and exact_matches == sentence_count,
        changed_sentences=changed_sentences,
        correct_corrections=correct_corrections,
        incorrect_corrections=incorrect_corrections,
        missed_corrections=missed_corrections,
        correction_precision=precision,
        correction_recall=recall,
        correction_f05=f05,
        overcorrections=overcorrections,
        overcorrection_rate=_safe_divide(
            overcorrections,
            sentence_count,
        ),
    )