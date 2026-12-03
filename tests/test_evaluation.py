import pytest

from common.evaluation import evaluate_selection


def test_perfect_corrections():
    source = {0: "I has a cat.", 1: "She go home."}
    predicted = {0: "I have a cat.", 1: "She goes home."}
    reference = {0: "I have a cat.", 1: "She goes home."}

    result = evaluate_selection(source, predicted, reference)

    assert result.exact_matches == 2
    assert result.exact_match_accuracy == 1.0
    assert result.paragraphs_exact_match
    assert result.correct_corrections == 2
    assert result.correction_precision == 1.0
    assert result.correction_recall == 1.0
    assert result.correction_f05 == pytest.approx(1.0)


def test_no_corrections():
    source = {0: "I has a cat."}
    predicted = {0: "I has a cat."}
    reference = {0: "I have a cat."}

    result = evaluate_selection(source, predicted, reference)

    assert result.missed_corrections == 1
    assert result.correct_corrections == 0
    assert result.correction_recall == 0.0


def test_incorrect_correction():
    source = {0: "I has a cat."}
    predicted = {0: "I had a cat."}
    reference = {0: "I have a cat."}

    result = evaluate_selection(source, predicted, reference)

    assert result.incorrect_corrections == 1
    assert result.correction_precision == 0.0


def test_overcorrection():
    source = {0: "I have a cat."}
    predicted = {0: "I has a cat."}
    reference = {0: "I have a cat."}

    result = evaluate_selection(source, predicted, reference)

    assert result.overcorrections == 1
    assert result.overcorrection_rate == 1.0


def test_mixed_results():
    source = {
        0: "I has a cat.",
        1: "She go home.",
        2: "They are happy.",
    }
    predicted = {
        0: "I have a cat.",
        1: "She go home.",
        2: "They is happy.",
    }
    reference = {
        0: "I have a cat.",
        1: "She goes home.",
        2: "They are happy.",
    }

    result = evaluate_selection(source, predicted, reference)

    assert result.correct_corrections == 1
    assert result.missed_corrections == 1
    assert result.incorrect_corrections == 0
    assert result.overcorrections == 1
    assert result.exact_matches == 1


def test_empty_input():
    result = evaluate_selection({}, {}, {})

    assert result.sentence_count == 0
    assert result.exact_match_accuracy == 0.0
    assert result.correction_f05 == 0.0
    assert not result.paragraphs_exact_match


def test_mismatched_prediction_ids():
    with pytest.raises(ValueError, match="Predicted sentence IDs"):
        evaluate_selection(
            {0: "Hello."},
            {1: "Hello."},
            {0: "Hello."},
        )


def test_mismatched_reference_ids():
    with pytest.raises(ValueError, match="Reference sentence IDs"):
        evaluate_selection(
            {0: "Hello."},
            {0: "Hello."},
            {1: "Hello."},
        )