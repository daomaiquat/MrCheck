"""Opt-in, one-edit Vietnamese repairs. No references or IDs at inference."""
import re
from vi.evaluation.grammar_edits import rejection_reasons

# Only contiguous noun phrases without punctuation or embedded clauses.
_NP = r"(?:[^\W\d_]+ ){0,7}"
_RULES = (
    ("time", r"^((?:Thế kỷ|Thế kỉ|Thập niên) (?:[IVX]+|[0-9]{2,4}) )(?=đã diễn ra )",
     lambda m: "Trong " + m[1][0].lower() + m[1][1:]),
    ("topic", r"^Về ((?:cảnh tượng|hiện tượng|sự việc|vấn đề|quyết định|sự kiện) (?:này|đó) )(?=đã (?:làm cho|khiến|gây ra) )",
     lambda m: m[1][0].upper() + m[1][1:]),
    ("relative_subject", r"^Với (những gì (?:mà )?(?:chúng ta|chúng tôi|họ|bạn) đã (?:làm được|đạt được|thực hiện) (?:trong (?:năm|tháng|tuần) qua )?)(?=là (?:niềm|kết quả|thành quả|minh chứng) )",
     lambda m: "N" + m[1][1:]),
    ("focus", r"^(Chính (?:doanh nghiệp|nhà trường|người dân|người lao động|họ|bạn|chúng tôi) )là (?=cũng có thể )",
     r"\1"),
    ("instrument", r"\b(được (?:ngăn đôi|ngăn cách|che chắn|phân cách) )(?=một (?:tấm|bức|lớp|hàng|vách) (?:bình phong|tường|kính|rào|rèm|gỗ|ngăn)\b)",
     r"\1bằng "),
    ("contrast", r"^((?:Mặc dù|Mặc dầu|Tuy) [^,;:!?.]{3,85}, )nên (?=" + _NP + r"vẫn )", r"\1"),
    ("paired", r"\b(không chỉ [^,;:!?.]{3,65}) nên còn (?=(?:được|có|là|phải|giúp|đo|kiểm tra|hỗ trợ|thực hiện) )",
     r"\1 mà còn "),
)


def structure_candidate(text, max_edit_ratio):
    if any(c in text for c in '"“”‘’«»\n') or text.rstrip().endswith("?"):
        return None
    matches = [(name, re.sub(pattern, replacement, text, count=1))
               for name, pattern, replacement in _RULES if re.search(pattern, text)]
    if len(matches) != 1:
        return None
    name, result = matches[0]
    if not rejection_reasons(text, result, max_edit_ratio):
        return name, result
    return None
