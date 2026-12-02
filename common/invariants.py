from collections.abc import Mapping, Sequence

from common.schema import CandidateRecord


def validate_candidate_pool(
    pool: Mapping[int, Sequence[CandidateRecord]],
) -> None:
    for sent_id, candidates in pool.items():
        if sent_id < 0:
            raise ValueError("Sentence ID must be non-negative")

        if not candidates:
            raise ValueError(f"Empty candidate pool for sentence {sent_id}")

        originals = [
            candidate
            for candidate in candidates
            if candidate.gen_source == "original"
        ]

        if len(originals) != 1:
            raise ValueError(
                f"Sentence {sent_id} must have exactly one original candidate"
            )

        original = originals[0]

        if original.sent_id != sent_id:
            raise ValueError("Candidate sentence ID does not match pool key")

        if original.candidate_text != original.source_text:
            raise ValueError("Original candidate must equal source text")

        seen = set()

        for candidate in candidates:
            if candidate.sent_id != sent_id:
                raise ValueError("Candidate sentence ID does not match pool key")

            if candidate.para_id != original.para_id:
                raise ValueError("Candidates belong to different paragraphs")

            if candidate.source_text != original.source_text:
                raise ValueError("Candidates have inconsistent source text")

            if candidate.candidate_text in seen:
                raise ValueError("Duplicate candidate text in pool")

            seen.add(candidate.candidate_text)


def validate_selection(
    pool: Mapping[int, Sequence[CandidateRecord]],
    selected: Mapping[int, CandidateRecord],
    change_budget: int | None = None,
) -> None:
    expected_ids = set(pool)
    selected_ids = set(selected)

    if expected_ids != selected_ids:
        raise ValueError("Selection sentence IDs do not match candidate pool")

    changed_count = 0

    for sent_id, candidate in selected.items():
        candidates = pool[sent_id]

        if candidate not in candidates:
            raise ValueError(
                f"Selected candidate does not belong to pool for sentence {sent_id}"
            )

        if candidate.gen_source != "original":
            changed_count += 1

    if change_budget is not None:
        if change_budget < 0:
            raise ValueError("change_budget must be non-negative")

        if changed_count > change_budget:
            raise ValueError("Selection exceeds change budget")


def validate_paragraph_selection(
    pool: Mapping[int, Sequence[CandidateRecord]],
    selected: Mapping[int, CandidateRecord],
    change_budget: int | None = None,
) -> None:
    validate_candidate_pool(pool)
    validate_selection(pool, selected, change_budget)