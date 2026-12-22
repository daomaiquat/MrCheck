"""Token-diff giữa câu gốc và câu đã sửa, trả issue kèm span ký tự.

Dùng chung cho hai nhánh: GECToR tiếng Việt (token = âm tiết whitespace) và
T5 tiếng Anh (token = từ whitespace). Span `[start, end)` là chỉ số ký tự
Python trong **đoạn gốc**, đã cộng lệch `base` của câu trong đoạn.
"""

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

TOKEN_PATTERN = re.compile(r"\S+")

def tokenize_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Token whitespace kèm offset `(token, start, end)` theo ký tự."""
    return [(m.group(), m.start(), m.end()) for m in TOKEN_PATTERN.finditer(text)]


@dataclass(frozen=True)
class DiffReasons:
    replace: str
    delete: str
    insert: str


def diff_issues(
    before: list[str],
    after: list[str],
    offsets: list[tuple[int, int]],
    *,
    base: int,
    sentence_index: int,
    sentence_end: int,
    default_category: str,
    reasons: DiffReasons,
    id_prefix: str,
) -> list[dict]:
    """So hai chuỗi token, trả danh sách issue dict theo contract `IssueItem`.

    `offsets` là offset ký tự (trong câu) của từng token `before`. `base` là
    vị trí bắt đầu câu trong đoạn gốc; `sentence_end` là vị trí kết thúc câu
    trong đoạn gốc (điểm chèn cuối câu).
    """
    if len(offsets) != len(before):
        raise ValueError("offsets phải cùng độ dài với before")

    issues: list[dict] = []
    matcher = SequenceMatcher(a=before, b=after, autojunk=False)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        if tag == "insert" or i1 == i2:
            insert_pos = offsets[i1][0] if i1 < len(offsets) else sentence_end
            span = (insert_pos, insert_pos)
        else:
            span = (offsets[i1][0], offsets[i2 - 1][1])

        if j1 == j2:  # delete: không có token bên đích
            reason = reasons.delete
            right = ""
        elif i1 == i2:  # insert: không có token bên nguồn
            reason = reasons.insert
            right = " ".join(after[j1:j2])
        else:  # replace
            reason = reasons.replace
            right = " ".join(after[j1:j2])

        issues.append(
            {
                "id": f"{id_prefix}-{sentence_index}-{len(issues)}",
                "category": default_category,
                "sentence_index": sentence_index,
                "wrong": " ".join(before[i1:i2]),
                "right": right,
                "reason": reason,
                "span": (base + span[0], base + span[1]),
            }
        )

    return issues


def apply_issues(text: str, issues: list[dict]) -> str:
    """Áp mọi issue lên đoạn gốc theo span, giữ nguyên phần không sửa.

    Issue sắp theo span, không chồng lấn (SequenceMatcher cho opcode rời rạc).
    Phép chèn có span rỗng và `right` khác rỗng; phép xóa có `right` rỗng.
    """
    if not issues:
        return text

    ordered = sorted(issues, key=lambda issue: (issue["span"][0], issue["span"][1]))
    parts: list[str] = []
    cursor = 0
    for issue in ordered:
        start, end = issue["span"]
        if start < cursor:
            raise ValueError("Issue chồng lấn khi áp vào đoạn gốc")
        verbatim = issue.get("application") == "verbatim"
        if not verbatim and not issue["right"] and start < end and end < len(text) and text[end].isspace():
            end += 1  # xóa token thì bỏ luôn một dấu cách theo sau
        parts.append(text[cursor:start])
        if not verbatim and start == end and issue["right"]:
            prefix = " " if start > 0 and not text[start - 1].isspace() else ""
            suffix = " " if start < len(text) and not text[start].isspace() else ""
            parts.append(prefix + issue["right"] + suffix)
        else:
            parts.append(issue["right"])
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)
