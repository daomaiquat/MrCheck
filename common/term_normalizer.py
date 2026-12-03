from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class TermOccurrence:
    sent_id: int
    term: str


@dataclass(frozen=True)
class TermCandidate:
    sent_id: int
    term: str
    margin: float


@dataclass(frozen=True)
class TermGroup:
    variants: tuple[str, ...]
    canonical: str


def edit_distance_at_most_one(first: str, second: str) -> bool:
    first = first.casefold()
    second = second.casefold()

    if first == second:
        return True

    if abs(len(first) - len(second)) > 1:
        return False

    if len(first) > len(second):
        first, second = second, first

    i = j = differences = 0

    while i < len(first) and j < len(second):
        if first[i] == second[j]:
            i += 1
            j += 1
            continue

        differences += 1
        if differences > 1:
            return False

        if len(first) == len(second):
            i += 1

        j += 1

    if j < len(second) or i < len(first):
        differences += 1

    return differences <= 1


def group_term_variants(
    occurrences: Sequence[TermOccurrence],
) -> list[tuple[str, ...]]:
    variants = sorted({
        occurrence.term
        for occurrence in occurrences
        if occurrence.term.strip()
    })

    groups = []
    assigned = set()

    for term in variants:
        if term in assigned:
            continue

        group = {
            other
            for other in variants
            if edit_distance_at_most_one(term, other)
        }

        assigned.update(group)
        groups.append(tuple(sorted(group, key=str.casefold)))

    return groups


def choose_canonical_form(
    variants: Sequence[str],
    occurrences: Sequence[TermOccurrence],
    candidates: Sequence[TermCandidate] = (),
) -> str:
    if not variants:
        raise ValueError("Term variants cannot be empty")

    counts = Counter(
        occurrence.term
        for occurrence in occurrences
        if occurrence.term in variants
    )

    max_count = max(counts.values(), default=0)
    most_common = [
        variant
        for variant in variants
        if counts[variant] == max_count
    ]

    if len(most_common) == 1:
        return most_common[0]

    margins = defaultdict(list)

    for candidate in candidates:
        if candidate.term in most_common:
            margins[candidate.term].append(candidate.margin)

    best = max(
        most_common,
        key=lambda term: (
            max(margins[term], default=float("-inf")),
            term.casefold(),
        ),
    )

    return best


def build_term_groups(
    occurrences: Sequence[TermOccurrence],
    candidates: Sequence[TermCandidate] = (),
) -> list[TermGroup]:
    groups = group_term_variants(occurrences)

    return [
        TermGroup(
            variants=variants,
            canonical=choose_canonical_form(
                variants,
                occurrences,
                candidates,
            ),
        )
        for variants in groups
    ]


def generate_normalization_candidates(
    groups: Sequence[TermGroup],
    candidate_pool: Mapping[int, Sequence[str]],
) -> dict[int, list[str]]:
    additions = defaultdict(list)

    for group in groups:
        for sent_id, terms in candidate_pool.items():
            if any(term in group.variants for term in terms):
                if (
                    group.canonical not in terms
                    and group.canonical not in additions[sent_id]
                ):
                    additions[sent_id].append(group.canonical)

    return dict(additions)