from dataclasses import dataclass
from math import sqrt
from typing import Mapping, Sequence

from common.schema import CandidateRecord


@dataclass(frozen=True)
class ScoringConfig:
    logp_weight: float
    pll_weight: float


@dataclass(frozen=True)
class CandidateScore:
    candidate: CandidateRecord
    logp_z: float | None
    pll_z: float | None
    score: float


def _z_scores(values):
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    std = sqrt(variance)

    if std == 0:
        return [0.0] * len(values)

    return [(value - mean) / std for value in values]


def score_candidate_pool(
    pool: Mapping[int, Sequence[CandidateRecord]],
    config: ScoringConfig,
) -> dict[int, list[CandidateScore]]:
    if config.logp_weight < 0 or config.pll_weight < 0:
        raise ValueError("Scoring weights must be non-negative")

    if config.logp_weight + config.pll_weight == 0:
        raise ValueError("At least one scoring weight must be positive")

    results = {}

    for sent_id, candidates in pool.items():
        if not candidates:
            results[sent_id] = []
            continue

        logp_available = [
            candidate.logp_tok is not None
            for candidate in candidates
        ]
        pll_available = [
            candidate.pll_tok is not None
            for candidate in candidates
        ]

        if config.logp_weight > 0 and not all(logp_available):
            raise ValueError(f"Missing logp_tok for sentence {sent_id}")

        if config.pll_weight > 0 and not all(pll_available):
            raise ValueError(f"Missing pll_tok for sentence {sent_id}")

        logp_values = (
            [candidate.logp_tok for candidate in candidates]
            if config.logp_weight > 0 else []
        )
        pll_values = (
            [candidate.pll_tok for candidate in candidates]
            if config.pll_weight > 0 else []
        )

        logp_z = _z_scores(logp_values) if logp_values else [None] * len(candidates)
        pll_z = _z_scores(pll_values) if pll_values else [None] * len(candidates)

        total_weight = config.logp_weight + config.pll_weight

        scores = []
        for index, candidate in enumerate(candidates):
            score = 0.0

            if logp_z[index] is not None:
                score += config.logp_weight * logp_z[index]

            if pll_z[index] is not None:
                score += config.pll_weight * pll_z[index]

            scores.append(
                CandidateScore(
                    candidate=candidate,
                    logp_z=logp_z[index],
                    pll_z=pll_z[index],
                    score=score / total_weight,
                )
            )

        results[sent_id] = scores

    return results


def calculate_margin(
    candidate_score: float,
    original_score: float,
) -> float:
    return candidate_score - original_score