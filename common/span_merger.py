from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

Span = Tuple[int, int]


def merge(text: str, spans: Sequence[Span], choices: Sequence[Optional[str]]) -> str:
    if len(spans) != len(choices):
        raise ValueError(f"số span ({len(spans)}) khác số câu chọn ({len(choices)})")
    if not text:
        return text
    out: List[str] = []
    pos = 0
    for (s, e), c in zip(spans, choices):
        out.append(text[pos:s])
        out.append(text[s:e] if c is None else c)
        pos = e
    out.append(text[pos:])
    return "".join(out)


def check_invariants(text: str, spans: Sequence[Span]) -> List[str]:
    errors = []
    prev = 0
    for i, (s, e) in enumerate(spans):
        if not (prev <= s < e <= len(text)):
            errors.append(f"span #{i} ({s},{e}) sai thứ tự / chồng lấn / vượt độ dài")
        prev = e
    if merge(text, spans, [None] * len(spans)) != text:
        errors.append("chọn toàn câu gốc nhưng không ra văn bản gốc")
    pos = 0
    for s, e in list(spans) + [(len(text), len(text))]:
        if text[pos:s].strip():
            errors.append(f"mất ký tự ngoài span: {text[pos:s]!r}")
        pos = e
    return errors
