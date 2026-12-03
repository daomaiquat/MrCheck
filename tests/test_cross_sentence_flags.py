from common.cross_sentence_flags import (
    CrossSentenceConfig,
    SentenceSignals,
    detect_cross_sentence_flags,
)


def test_detect_unresolved_pronoun():
    signals = {
        0: SentenceSignals(entities=("John",)),
        1: SentenceSignals(unresolved_pronouns=("He",)),
    }

    flags = detect_cross_sentence_flags(
        signals,
        CrossSentenceConfig(),
    )

    assert len(flags) == 1
    assert flags[0].type == "pronoun_antecedent_across_sentence"
    assert flags[0].evidence["pronoun"] == "He"


def test_no_flag_without_previous_entity():
    signals = {
        0: SentenceSignals(),
        1: SentenceSignals(unresolved_pronouns=("He",)),
    }

    flags = detect_cross_sentence_flags(
        signals,
        CrossSentenceConfig(),
    )

    assert flags == []


def test_detect_verb_change():
    signals = {
        0: SentenceSignals(verbs=("run", "walk")),
        1: SentenceSignals(verbs=("eat", "sleep")),
    }

    flags = detect_cross_sentence_flags(
        signals,
        CrossSentenceConfig(verb_change_threshold=0.8),
    )

    assert any(flag.type == "unusual_verb_change" for flag in flags)


def test_no_verb_change_flag_when_similar():
    signals = {
        0: SentenceSignals(verbs=("run", "walk")),
        1: SentenceSignals(verbs=("run", "walk")),
    }

    flags = detect_cross_sentence_flags(
        signals,
        CrossSentenceConfig(verb_change_threshold=0.8),
    )

    assert not any(flag.type == "unusual_verb_change" for flag in flags)


def test_detect_pll_spike():
    signals = {
        0: SentenceSignals(boundary_pll=-5.0),
        1: SentenceSignals(boundary_pll=-2.0),
    }

    flags = detect_cross_sentence_flags(
        signals,
        CrossSentenceConfig(pll_spike_threshold=2.0),
    )

    assert any(flag.type == "pll_boundary_spike" for flag in flags)


def test_no_pll_flag_without_scores():
    signals = {
        0: SentenceSignals(),
        1: SentenceSignals(),
    }

    flags = detect_cross_sentence_flags(
        signals,
        CrossSentenceConfig(pll_spike_threshold=1.0),
    )

    assert flags == []


def test_non_adjacent_sentences_are_not_compared():
    signals = {
        0: SentenceSignals(entities=("John",)),
        2: SentenceSignals(unresolved_pronouns=("He",)),
    }

    flags = detect_cross_sentence_flags(
        signals,
        CrossSentenceConfig(),
    )

    assert flags == []


def test_empty_signals():
    assert detect_cross_sentence_flags(
        {},
        CrossSentenceConfig(),
    ) == []