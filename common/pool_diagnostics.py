from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from common.schema import CandidateRecord


@dataclass(frozen=True)
class PoolDiagnostics:
    sentence_count: int
    total_candidates: int
    average_candidates: float
    original_only_sentences: int
    original_only_ratio: float
    duplicate_candidates: int
    filtered_candidates: int
    sentences_without_generated_candidates: int


def diagnose_candidate_pool(
    original_pool: Mapping[int, Sequence[CandidateRecord]],
    filtered_pool: Mapping[int, Sequence[CandidateRecord]] | None = None,
    filtered_counts: Mapping[int, int] | None = None,
) -> PoolDiagnostics:
    sentence_count = len(original_pool)

    total_candidates = sum(
        len(candidates)
        for candidates in original_pool.values()
    )

    original_only_sentences = sum(
        len([
            candidate
            for candidate in candidates
            if candidate.gen_source != "original"
        ]) == 0
        for candidates in original_pool.values()
    )

    duplicate_candidates = sum(
        len(candidates)
        - len({candidate.candidate_text for candidate in candidates})
        for candidates in original_pool.values()
    )

    if filtered_pool is None:
        filtered_pool = original_pool

    if set(filtered_pool) != set(original_pool):
        raise ValueError("Original and filtered pool sentence IDs differ")

    filtered_candidates = (
        sum(filtered_counts.values())
        if filtered_counts is not None
        else sum(
            max(0, len(original_pool[sent_id]) - len(filtered_pool[sent_id]))
            for sent_id in original_pool
        )
    )

    sentences_without_generated = sum(
        not any(
            candidate.gen_source != "original"
            for candidate in candidates
        )
        for candidates in filtered_pool.values()
    )

    return PoolDiagnostics(
        sentence_count=sentence_count,
        total_candidates=total_candidates,
        average_candidates=(
            total_candidates / sentence_count
            if sentence_count else 0.0
        ),
        original_only_sentences=original_only_sentences,
        original_only_ratio=(
            original_only_sentences / sentence_count
            if sentence_count else 0.0
        ),
        duplicate_candidates=duplicate_candidates,
        filtered_candidates=filtered_candidates,
        sentences_without_generated_candidates=sentences_without_generated,
    )