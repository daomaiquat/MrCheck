from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from common.schema import CandidateRecord
from common.scoring import CandidateScore


@dataclass(frozen=True)
class SelectionConfig:
    transition_weight: float
    change_budget: int | None = None


@dataclass(frozen=True)
class SelectionResult:
    selected: dict[int, CandidateRecord]
    total_score: float
    changed_count: int


def select_candidates(
    scored_pool: Mapping[int, Sequence[CandidateScore]],
    config: SelectionConfig,
    gain_fn: Callable[[CandidateRecord, CandidateRecord], float] | None = None,
) -> SelectionResult:
    if config.change_budget is not None and config.change_budget < 0:
        raise ValueError("change_budget must be non-negative")

    if not scored_pool:
        return SelectionResult({}, 0.0, 0)

    sent_ids = sorted(scored_pool)

    if sent_ids != list(range(len(sent_ids))):
        raise ValueError("Sentence IDs must be contiguous and start from zero")

    if any(not scored_pool[sent_id] for sent_id in sent_ids):
        raise ValueError("Every sentence must have at least one candidate")

    if config.transition_weight != 0 and gain_fn is None:
        raise ValueError("gain_fn is required when transition_weight is non-zero")

    max_changes = (
        config.change_budget
        if config.change_budget is not None
        else len(sent_ids)
    )

    states = {
        (0, 0): (0.0, [])
    }

    for sent_id in sent_ids:
        next_states = {}

        for (previous_index, changes), (total, path) in states.items():
            previous_candidate = (
                path[-1].candidate if path else None
            )

            for candidate_index, item in enumerate(scored_pool[sent_id]):
                candidate = item.candidate
                is_changed = candidate.gen_source != "original"
                new_changes = changes + int(is_changed)

                if new_changes > max_changes:
                    continue

                transition_score = 0.0
                if previous_candidate is not None and gain_fn is not None:
                    transition_score = (
                        config.transition_weight
                        * gain_fn(previous_candidate, candidate)
                    )

                new_total = total + item.score + transition_score
                new_path = path + [item]

                key = (candidate_index, new_changes)
                current = next_states.get(key)

                if current is None or new_total > current[0]:
                    next_states[key] = (new_total, new_path)

        states = next_states

    if not states:
        raise ValueError("No valid selection satisfies the change budget")

    best_total, best_path = max(
        states.values(),
        key=lambda state: state[0],
    )

    selected = {
        sent_id: item.candidate
        for sent_id, item in zip(sent_ids, best_path)
    }

    changed_count = sum(
        candidate.gen_source != "original"
        for candidate in selected.values()
    )

    return SelectionResult(
        selected=selected,
        total_score=best_total,
        changed_count=changed_count,
    )