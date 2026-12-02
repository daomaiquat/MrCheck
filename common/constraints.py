from collections import Counter
from dataclasses import dataclass
from typing import Mapping

from common.schema import CandidateRecord


@dataclass(frozen=True)
class ConstraintConfig:
    preserve_entities: bool = True
    preserve_numbers: bool = True
    min_similarity: float | None = None
    min_pll_delta: float | None = None


@dataclass(frozen=True)
class CandidateFeatures:
    source_entities: tuple[str, ...] = ()
    candidate_entities: tuple[str, ...] = ()
    source_numbers: tuple[str, ...] = ()
    candidate_numbers: tuple[str, ...] = ()
    similarity: float | None = None
    source_pll: float | None = None
    candidate_pll: float | None = None


@dataclass
class ConstraintResult:
    pool: dict[int, list[CandidateRecord]]
    filtered_counts: dict[int, int]


def _same_multiset(source, candidate):
    return Counter(source) == Counter(candidate)


def _passes(candidate, features, config):
    if candidate.gen_source == "original":
        return True

    if features is None:
        if config.min_similarity is not None:
            raise ValueError("Missing similarity score")
        if config.min_pll_delta is not None:
            raise ValueError("Missing PLL score")
        if config.preserve_entities or config.preserve_numbers:
            raise ValueError(
                f"Missing constraint features for candidate: "
                f"sent_id={candidate.sent_id}"
            )
        return True

    if config.preserve_entities and not _same_multiset(
        features.source_entities,
        features.candidate_entities,
    ):
        return False

    if config.preserve_numbers and not _same_multiset(
        features.source_numbers,
        features.candidate_numbers,
    ):
        return False

    if config.min_similarity is not None:
        if features.similarity is None:
            raise ValueError("Missing similarity score")
        if features.similarity < config.min_similarity:
            return False

    if config.min_pll_delta is not None:
        if features.source_pll is None or features.candidate_pll is None:
            raise ValueError("Missing PLL score")
        if features.candidate_pll - features.source_pll < config.min_pll_delta:
            return False

    return True


def filter_candidate_pool(
    pool: Mapping[int, list[CandidateRecord]],
    features: Mapping[tuple[int, str], CandidateFeatures],
    config: ConstraintConfig,
) -> ConstraintResult:
    filtered_pool = {}
    filtered_counts = {}

    for sent_id, candidates in pool.items():
        kept = []
        removed = 0

        for candidate in candidates:
            feature = features.get((sent_id, candidate.candidate_text))

            if _passes(candidate, feature, config):
                kept.append(candidate)
            else:
                removed += 1

        originals = [
            candidate for candidate in candidates
            if candidate.gen_source == "original"
        ]

        if originals and not any(
            candidate.gen_source == "original" for candidate in kept
        ):
            kept.insert(0, originals[0])

        filtered_pool[sent_id] = kept
        filtered_counts[sent_id] = removed

    return ConstraintResult(
        pool=filtered_pool,
        filtered_counts=filtered_counts,
    )