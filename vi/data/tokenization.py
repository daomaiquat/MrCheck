"""Syllable and punctuation tokenization with verbatim character offsets."""

import re

PUNCT_CHARS = set(",.;:!?()[]{}\"“”'’…-/–—%&*+=<>|~^")


def tokenize_with_offsets(text: str, punct_mode: str = "keep") -> list[tuple[str, int, int]]:
    """Tách câu kèm offset ký tự ``(token, start, end)`` — dùng để chiếu slot VSEC."""
    if punct_mode == "keep":
        return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    if punct_mode != "split":
        raise ValueError(f"punct_mode không hợp lệ: {punct_mode!r}")
    out: list[tuple[str, int, int]] = []
    start: int | None = None
    buffer = ""
    for i, ch in enumerate(text):
        if ch in PUNCT_CHARS:
            if buffer:
                out.append((buffer, start, i))  # type: ignore[arg-type]
                buffer, start = "", None
            out.append((ch, i, i + 1))
        elif ch.isspace():
            if buffer:
                out.append((buffer, start, i))  # type: ignore[arg-type]
                buffer, start = "", None
        else:
            if start is None:
                start = i
            buffer += ch
    if buffer:
        out.append((buffer, start, len(text)))  # type: ignore[arg-type]
    return out


def tokenize(text: str, punct_mode: str = "keep") -> list[str]:
    """Tách câu thành đơn vị tag. ``keep`` = whitespace, ``split`` = dấu câu riêng."""
    return [token for token, _, _ in tokenize_with_offsets(text, punct_mode)]
