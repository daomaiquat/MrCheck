from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from common.candidate_pool import build_candidate_pool
from common.constraints import (
    CandidateFeatures,
    ConstraintConfig,
    filter_candidate_pool,
)
from common.invariants import validate_paragraph_selection
from common.schema import CandidateRecord, ParagraphRecord
from common.scoring import ScoringConfig, score_candidate_pool
from common.selection import (
    SelectionConfig,
    SelectionResult,
    select_candidates,
)


@dataclass(frozen=True)
class RunConfig:
    constraints: ConstraintConfig
    scoring: ScoringConfig
    selection: SelectionConfig


@dataclass(frozen=True)
class RunResult:
    candidate_pool: dict[int, list[CandidateRecord]]
    filtered_pool: dict[int, list[CandidateRecord]]
    filtered_counts: dict[int, int]
    selection: SelectionResult


def run_paragraph(
    paragraph: ParagraphRecord,
    candidates: Sequence[CandidateRecord],
    features: Mapping[tuple[int, str], CandidateFeatures],
    config: RunConfig,
    gain_fn: Callable[
        [CandidateRecord, CandidateRecord], float
    ] | None = None,
) -> RunResult:
    candidate_pool = build_candidate_pool(paragraph, candidates)

    filtered = filter_candidate_pool(
        candidate_pool,
        features,
        config.constraints,
    )

    scored_pool = score_candidate_pool(
        filtered.pool,
        config.scoring,
    )

    selection = select_candidates(
        scored_pool,
        config.selection,
        gain_fn,
    )

    validate_paragraph_selection(
        filtered.pool,
        selection.selected,
        config.selection.change_budget,
    )

    return RunResult(
        candidate_pool=candidate_pool,
        filtered_pool=filtered.pool,
        filtered_counts=filtered.filtered_counts,
        selection=selection,
    )