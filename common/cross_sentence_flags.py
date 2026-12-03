from dataclasses import dataclass
from typing import Mapping, Sequence

from common.schema import SelectionFlag


@dataclass(frozen=True)
class SentenceSignals:
    entities: tuple[str, ...] = ()
    pronouns: tuple[str, ...] = ()
    unresolved_pronouns: tuple[str, ...] = ()
    verbs: tuple[str, ...] = ()
    boundary_pll: float | None = None


@dataclass(frozen=True)
class CrossSentenceConfig:
    verb_change_threshold: float | None = None
    pll_spike_threshold: float | None = None


def detect_cross_sentence_flags(
    signals: Mapping[int, SentenceSignals],
    config: CrossSentenceConfig,
) -> list[SelectionFlag]:
    flags = []

    sent_ids = sorted(signals)

    for previous_id, current_id in zip(sent_ids, sent_ids[1:]):
        if current_id != previous_id + 1:
            continue

        previous = signals[previous_id]
        current = signals[current_id]

        previous_entities = set(previous.entities)

        for pronoun in current.unresolved_pronouns:
            if previous_entities:
                flags.append(
                    SelectionFlag(
                        type="pronoun_antecedent_across_sentence",
                        span=(current_id, current_id + 1),
                        evidence={
                            "pronoun": pronoun,
                            "previous_entities": sorted(previous_entities),
                        },
                    )
                )

        if config.verb_change_threshold is not None:
            previous_verbs = set(previous.verbs)
            current_verbs = set(current.verbs)

            if previous_verbs and current_verbs:
                overlap = len(previous_verbs & current_verbs)
                union = len(previous_verbs | current_verbs)
                similarity = overlap / union

                change = 1.0 - similarity

                if change >= config.verb_change_threshold:
                    flags.append(
                        SelectionFlag(
                            type="unusual_verb_change",
                            span=(previous_id, current_id + 1),
                            evidence={
                                "previous_verbs": sorted(previous_verbs),
                                "current_verbs": sorted(current_verbs),
                                "change_score": change,
                            },
                        )
                    )

        if config.pll_spike_threshold is not None:
            previous_pll = previous.boundary_pll
            current_pll = current.boundary_pll

            if previous_pll is not None and current_pll is not None:
                spike = current_pll - previous_pll

                if spike >= config.pll_spike_threshold:
                    flags.append(
                        SelectionFlag(
                            type="pll_boundary_spike",
                            span=(previous_id, current_id + 1),
                            evidence={
                                "previous_boundary_pll": previous_pll,
                                "current_boundary_pll": current_pll,
                                "spike": spike,
                            },
                        )
                    )

    return flags