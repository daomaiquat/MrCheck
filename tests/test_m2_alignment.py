import pytest

from en.data.m2_loader import M2Example
from en.data.m2_alignment import align_sentences
from en.data.m2_alignment import evaluate_m2_segmentation

def test_exact_alignment():
    text = "I like apples. She likes oranges."
    examples = [
        M2Example("I like apples.", []),
        M2Example("She likes oranges.", []),
    ]

    result = align_sentences(text, examples)

    assert result["split_count"] == 2
    assert result["m2_count"] == 2
    assert result["matched_count"] == 2
    assert result["exact_match_rate"] == 1.0
    assert result["mismatches"] == []


def test_whitespace_normalization():
    text = "I like apples. She likes oranges."
    examples = [
        M2Example("I  like   apples.", []),
        M2Example("She likes oranges.", []),
    ]

    result = align_sentences(text, examples)

    assert result["matched_count"] == 2
    assert result["exact_match_rate"] == 1.0


def test_mismatched_sentence():
    text = "I like apples. She likes oranges."
    examples = [
        M2Example("I like apples.", []),
        M2Example("She likes bananas.", []),
    ]

    result = align_sentences(text, examples)

    assert result["matched_count"] == 1
    assert result["exact_match_rate"] == 0.5
    assert len(result["mismatches"]) == 1


def test_sentence_count_mismatch():
    text = "I like apples. She likes oranges."
    examples = [
        M2Example("I like apples.", []),
    ]

    result = align_sentences(text, examples)

    assert result["split_count"] == 2
    assert result["m2_count"] == 1
    assert result["matched_count"] == 1
    assert result["exact_match_rate"] == 1.0
    assert result["mismatches"][0]["type"] == "delete"


def test_empty_input():
    result = align_sentences("", [])

    assert result["split_count"] == 0
    assert result["m2_count"] == 0
    assert result["matched_count"] == 0
    assert result["exact_match_rate"] == 0.0


def test_invalid_text():
    with pytest.raises(TypeError):
        align_sentences(None, [])


def test_invalid_examples():
    with pytest.raises(TypeError):
        align_sentences("Hello.", None)


def test_evaluate_m2_segmentation():
    examples = [
        M2Example("I like apples.", []),
        M2Example("She likes oranges.", []),
        M2Example("Hello. How are you?", []),
    ]

    result = evaluate_m2_segmentation(examples)

    assert result["total"] == 3
    assert result["single_sentence"] == 2
    assert result["multiple_sentences"] == 1
    assert result["empty"] == 0
    assert result["boundary_agreement_rate"] == 2 / 3
    assert len(result["mismatches"]) == 1


def test_evaluate_m2_segmentation_empty():
    result = evaluate_m2_segmentation([])

    assert result["total"] == 0
    assert result["single_sentence"] == 0
    assert result["multiple_sentences"] == 0
    assert result["empty"] == 0
    assert result["boundary_agreement_rate"] == 0.0
    assert result["mismatches"] == []


def test_evaluate_m2_segmentation_empty_sentence():
    examples = [M2Example("", [])]

    result = evaluate_m2_segmentation(examples)

    assert result["total"] == 1
    assert result["empty"] == 1
    assert result["boundary_agreement_rate"] == 0.0


def test_evaluate_m2_segmentation_invalid_input():
    with pytest.raises(TypeError):
        evaluate_m2_segmentation(None)
