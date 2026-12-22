"""Nhận diện đầu vào là tiếng Việt hay tiếng Anh (plan I.2).

Heuristic rập khuôn demo FE: ưu tiên ký tự dấu tiếng Việt, sau đó so số từ
chức năng đặc trưng của từng ngôn ngữ. Chỉ phân biệt vi/en, không đo độ tin cậy.
"""

import re

from api.schemas import LANG_LABELS

_VI_DIACRITICS = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]"
)
_VI_WORDS = re.compile(
    r"\b(của|và|là|không|những|được|người|cho|này|một|các|trong|khi|với|"
    r"về|đã|đang|cũng|tôi|bạn|mình|anh|chị|em|rất|nên|vì|như|từ|của|vào)\b",
    re.IGNORECASE,
)
_EN_WORDS = re.compile(
    r"\b(the|is|are|was|were|of|to|and|in|that|it|for|with|not|this|but|"
    r"they|at|have|has|had|you|we|she|he|her|his|their|my|our|will|would)\b",
    re.IGNORECASE,
)


def detect_language(text: str) -> str:
    """Trả về "vi" hoặc "en" cho văn bản đầu vào."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if _VI_DIACRITICS.search(text):
        return "vi"

    vi_score = len(_VI_WORDS.findall(text))
    en_score = len(_EN_WORDS.findall(text))
    if vi_score == 0 and en_score == 0:
        return "en" if re.search(r"[A-Za-z]", text) else "vi"
    return "vi" if vi_score > en_score else "en"


def lang_label(lang: str) -> str:
    return LANG_LABELS[lang]
