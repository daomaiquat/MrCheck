"""Normalize only model outputs; callers must preserve selected originals."""
import re
import unicodedata


def normalize_nfc(text):
    return unicodedata.normalize("NFC", text)


def normalize_generated(text, source):
    text = re.sub(r"\s+", " ", normalize_nfc(text)).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    # Restore source conventions when the generator adds a period or capitalization.
    if text.endswith(".") and not source.rstrip().endswith((".", "!", "?", "…", '"', '”')):
        text = text[:-1].rstrip()
    if text and source and source[0].islower():
        text = text[0].lower() + text[1:]
    return text
