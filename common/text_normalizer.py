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