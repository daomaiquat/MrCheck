"""Conservative sentence corruptions for the grammar v2 training corpus."""

import re
from collections.abc import Iterator

ASPECT = r"đã|sẽ|đang|từng|vừa|mới|sắp|cũng|vẫn|đều"
PREDICATE = rf"(?:{ASPECT}|có|được|bị|là|gồm|trở thành|cho thấy|mang lại)"
SUBJECT = (
    r"(?:Việc|Sự|Cuộc|Kết quả|Quá trình|Hiện tượng|"
    r"Công ty|Đội tuyển|Người dân|Các nhà khoa học|Những người dân|"
    r"Bộ phim|Trận đấu|Đoàn tàu|Bảo tàng|Thành phố|Cuốn sách|Cây cầu|Dự án)"
    r"(?: [^\W\d_]+){1,7}?"
)
SUBJECT_START = re.compile(rf"^({SUBJECT}) (?={PREDICATE}\b)")
ADVERB_IN_COMPOUND = re.compile(
    rf"\b({ASPECT}|không|chưa) (trở thành|hoàn thành|phát triển|hình thành|xuất hiện|"
    r"công nhận|thành lập|tiến hành|hoạt động|thực hiện|nghiên cứu|xác định|"
    r"sử dụng|xây dựng|áp dụng|thiết lập|ra mắt|giành được|đạt được|tiếp tục|tham gia|"
    r"tổ chức|phát hành|phát hiện|giải quyết|thay đổi|trình bày|bắt đầu|kết thúc|"
    r"chuyển đổi|trở lại|cải thiện|cung cấp|sản xuất|phục vụ|hợp tác|thừa nhận|"
    r"tạo ra|tái hiện|xuất bản|khởi động|đề xuất|tái lập|bảo vệ|khôi phục|"
    r"suy giảm|mở rộng|đóng góp|tăng trưởng|kết hợp|kết nối|tách rời)\b"
)
VOICE_ORDER = re.compile(r"\b(đã|sẽ|đang|vẫn) (được|bị) (?=[^\W\d_]+)")
BALANCED_PUNCTUATION = re.compile(r"“[^“”\n]{2,80}”|\([^()\n]{2,80}\)")
CONNECTIVES = (
    (r"vì|bởi vì|do", r"nên|cho nên"),
    (r"tuy|mặc dù", r"nhưng|song"),
    (r"nếu", r"thì"),
)
HARD = re.compile(
    rf"\d|[%°‰]|\b(?:{ASPECT}|của|thì|là|mà|để|cho nên|tuy nhiên|bởi vì|mặc dù)\b"
    r"|[,;:]",
    re.IGNORECASE,
)


def hard_negative(text: str) -> bool:
    """Identify clean controls with cues likely to attract an edit."""
    return bool(HARD.search(text) or any(
        word[:1].isupper() and word[1:].islower() for word in text.split()[1:]
    ))


def corruptions(text: str) -> Iterator[tuple[int, str, str]]:
    """Yield single rule-based changes. Every candidate is subject to audit."""
    for match in re.finditer(rf"\b({ASPECT}) (?=[^\W\d_])", text, re.IGNORECASE):
        marker = match[1].lower()
        yield 1, "v2_extra_aspect", text[:match.end()] + marker + " " + text[match.end():]

    for first, second in CONNECTIVES:
        pattern = rf"\b(?:{first})\b[^,;:.!?]{{3,150}}, (?:{second})\b"
        for match in re.finditer(pattern, text, re.IGNORECASE):
            connector = re.search(rf"(?:{second})$", match[0], re.IGNORECASE)
            assert connector is not None
            end = match.end()
            yield 1, "v2_extra_connective", text[:end] + " " + connector[0].lower() + text[end:]

    for match in ADVERB_IN_COMPOUND.finditer(text):
        left, right = match[2].split(" ", 1)
        replacement = f"{left} {match[1]} {right}"
        yield 2, "v2_aspect_order", text[:match.start()] + replacement + text[match.end():]
        i = match.start(1) + len(match[1])
        yield 4, "v2_extra_predicate_comma", text[:i] + "," + text[i:]

    for match in VOICE_ORDER.finditer(text):
        replacement = f"{match[2]} {match[1]} "
        yield 2, "v2_voice_order", text[:match.start()] + replacement + text[match.end():]

    subject = SUBJECT_START.match(text)
    if subject:
        # Put the noun phrase inside an introductory PP, leaving a subjectless clause.
        lowered = text[:1].lower() + text[1:]
        prefix = "Thông qua" if text.startswith(("Việc ", "Quá trình ")) else "Qua"
        yield 3, "v2_subject_as_adjunct", f"{prefix} {lowered}"
        if text.startswith(("Cuộc ", "Quá trình ")):
            yield 3, "v2_subject_as_context", f"Trong {lowered}"
        if text.startswith("Việc "):
            yield 3, "v2_subject_as_method", f"Bằng {lowered}"
        if text.startswith(("Sự ", "Hiện tượng ")):
            yield 3, "v2_subject_as_cause", f"Do {lowered}"
        end = subject.end(1)
        yield 4, "v2_extra_subject_comma", text[:end] + "," + text[end:]

    for match in BALANCED_PUNCTUATION.finditer(text):
        opening, closing = match[0][0], match[0][-1]
        if text.count(opening) == text.count(closing) == 1:
            i = match.end() - 1
            yield 4, "v2_missing_closer", text[:i] + text[i + 1:]
