import re
import unicodedata


def normalize_nfc(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    return unicodedata.normalize("NFC", text)


def normalize_generated_text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    text = normalize_nfc(text)

    # Normalize line endings and non-breaking spaces.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")

    # Remove control characters except whitespace.
    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Cc" or char in "\n\t"
    )

    # Collapse consecutive whitespace into a single space.
    text = re.sub(r"\s+", " ", text).strip()

    return text


def normalize_generated(text, source):
    text = re.sub(r"\s+", " ", normalize_nfc(text)).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    # Restore source conventions when the generator adds a period or capitalization.
    if text.endswith(".") and not source.rstrip().endswith((".", "!", "?", "…", '"', '”')):
        text = text[:-1].rstrip()
    if text and source and source[0].islower():
        text = text[0].lower() + text[1:]
    return text
