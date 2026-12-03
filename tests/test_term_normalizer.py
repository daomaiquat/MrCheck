import pytest

from common.term_normalizer import (
    TermCandidate,
    TermOccurrence,
    build_term_groups,
    choose_canonical_form,
    edit_distance_at_most_one,
    generate_normalization_candidates,
    group_term_variants,
)


def test_edit_distance_same_term():
    assert edit_distance_at_most_one("Hanoi", "hanoi")


def test_edit_distance_one_insertion():
    assert edit_distance_at_most_one("color", "colour")


def test_edit_distance_one_substitution():
    assert edit_distance_at_most_one("cat", "bat")


def test_edit_distance_one_deletion():
    assert edit_distance_at_most_one("TPHCM", "TPHMC") is False
    assert edit_distance_at_most_one("Hanoii", "Hanoi")


def test_edit_distance_more_than_one():
    assert not edit_distance_at_most_one("cat", "dog")


def test_group_variants():
    occurrences = [
        TermOccurrence(0, "Hanoi"),
        TermOccurrence(1, "hanoi"),
        TermOccurrence(2, "Hanoii"),
        TermOccurrence(3, "London"),
    ]

    groups = group_term_variants(occurrences)

    assert len(groups) == 2
    assert any(set(group) == {"Hanoi", "hanoi", "Hanoii"} for group in groups)


def test_canonical_by_frequency():
    occurrences = [
        TermOccurrence(0, "Hanoi"),
        TermOccurrence(1, "Hanoi"),
        TermOccurrence(2, "Hanoii"),
    ]

    assert choose_canonical_form(
        ["Hanoi", "Hanoii"],
        occurrences,
    ) == "Hanoi"


def test_canonical_tie_by_margin():
    occurrences = [
        TermOccurrence(0, "Hanoi"),
        TermOccurrence(1, "Hanoii"),
    ]

    candidates = [
        TermCandidate(2, "Hanoi", 0.2),
        TermCandidate(3, "Hanoii", 0.8),
    ]

    assert choose_canonical_form(
        ["Hanoi", "Hanoii"],
        occurrences,
        candidates,
    ) == "Hanoii"


def test_generate_normalization_candidates():
    occurrences = [
        TermOccurrence(0, "Hanoi"),
        TermOccurrence(1, "Hanoii"),
    ]

    candidates = [
        TermCandidate(2, "Hanoi", 0.8),
    ]

    groups = build_term_groups(occurrences, candidates)

    additions = generate_normalization_candidates(
        groups,
        {
            0: ["Hanoi"],
            1: ["Hanoii"],
        },
    )

    assert additions[1] == ["Hanoi"]
    assert 0 not in additions


def test_empty_variants_raise():
    with pytest.raises(ValueError, match="cannot be empty"):
        choose_canonical_form([], [])