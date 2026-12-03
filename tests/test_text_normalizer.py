import unicodedata

import pytest

from common.text_normalizer import (
    normalize_generated_text,
    normalize_nfc,
)


def test_normalize_nfc():
    text = "cafe\u0301"
    result = normalize_nfc(text)

    assert result == "café"
    assert unicodedata.is_normalized("NFC", result)


def test_normalize_generated_text():
    text = "  This   is   a test.  "
    assert normalize_generated_text(text) == "This is a test."


def test_normalize_line_endings():
    text = "First sentence.\r\nSecond sentence.\rThird sentence."
    result = normalize_generated_text(text)

    assert result == "First sentence. Second sentence. Third sentence."


def test_normalize_non_breaking_space():
    text = "This\u00a0is a test."
    assert normalize_generated_text(text) == "This is a test."


def test_remove_control_characters():
    text = "Hello\x00 world."
    assert normalize_generated_text(text) == "Hello world."


def test_preserve_punctuation_and_words():
    text = "This are a test... Really?!"
    assert normalize_generated_text(text) == "This are a test... Really?!"


def test_empty_text():
    assert normalize_generated_text("") == ""
    assert normalize_generated_text("   ") == ""


@pytest.mark.parametrize("function", [normalize_nfc, normalize_generated_text])
def test_reject_non_string_input(function):
    with pytest.raises(TypeError):
        function(None)