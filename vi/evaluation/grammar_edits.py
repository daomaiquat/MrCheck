"""Surface edit checks shared by the grammar audit and Step 0 scoring."""

from collections import Counter
from difflib import SequenceMatcher
import re

from common.text_normalizer import normalize_nfc

FUNCTION_WORDS = frozenset(
    "đã đang sẽ vừa mới còn lại cũng vẫn đều chỉ rất thật hơi của thì là mà để vì bởi "
    "cho với về trong tại từ đến theo qua bằng nên nhưng và hoặc hay rằng được bị này ấy đó "
    "các những mỗi mọi một từng rồi nếu dù tuy".split()
)
PROTECTED_PHRASES = ("thủy điện", "thủy sản", "thỏa đáng")
EDITABLE_CONNECTORS = (("cho", "nên"), ("tuy", "nhiên"), ("bởi", "vì"), ("mặc", "dù"))
TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
NUMBER = re.compile(
    r"\d+(?:[.,:/-]\d+)*(?:\s*(?:°\s*[CF]?|[%‰₫]|(?:kg|km|cm|mm|mg|ha|ml|m²|m³|m|g|l|h|vnđ|usd)\b))?",
    re.IGNORECASE,
)


def edit_tokens(text: str) -> list[str]:
    return TOKEN.findall(normalize_nfc(text))


def edit_spans(source: list[str], target: list[str]):
    left = [token.casefold() for token in source]
    right = [token.casefold() for token in target]
    return (span for span in SequenceMatcher(None, left, right, autojunk=False).get_opcodes()
            if span[0] != "equal")


def is_function_word(token: str) -> bool:
    return token.casefold() in FUNCTION_WORDS


def _capitalized_tokens(tokens: list[str]) -> Counter:
    return Counter(
        token for index, token in enumerate(tokens)
        if token.isupper() or (index > 0 and token.istitle() and token.isalpha())
    )


def _phrase_count(tokens: list[str], phrase: str) -> int:
    words = phrase.split()
    folded = [token.casefold() for token in tokens]
    return sum(folded[i:i + len(words)] == words for i in range(len(folded)))


def rejection_reasons(source: str, candidate: str, max_edit_ratio: float) -> list[str]:
    src = edit_tokens(source)
    dst = edit_tokens(candidate)
    reasons = []
    source_numbers = Counter(re.sub(r"\s+", "", value.casefold()) for value in NUMBER.findall(source))
    candidate_numbers = Counter(re.sub(r"\s+", "", value.casefold()) for value in NUMBER.findall(candidate))
    if source_numbers != candidate_numbers:
        reasons.append("numbers_or_units")
    if _capitalized_tokens(src) - _capitalized_tokens(dst):
        reasons.append("capitalized_token_removed")
    if any(_phrase_count(src, phrase) > _phrase_count(dst, phrase) for phrase in PROTECTED_PHRASES):
        reasons.append("protected_phrase_removed")

    # Counting net loss lets reordered words survive the delete/insert alignment.
    lost = Counter(t.casefold() for t in src) - Counter(t.casefold() for t in dst)
    cost = 0
    for kind, i, j, k, end in edit_spans(src, dst):
        cost += max(j - i, end - k)
        if kind == "delete" or (kind == "replace" and j - i > end - k):
            removed = [token.casefold() for token in src[i:j]]
            connector_positions = {
                position
                for offset in range(len(removed) - 1)
                if tuple(removed[offset:offset + 2]) in EDITABLE_CONNECTORS
                and all(lost[token] for token in removed[offset:offset + 2])
                for position in (offset, offset + 1)
            }
            if any(lost[token] and token.isalpha() and not is_function_word(token)
                   and offset not in connector_positions for offset, token in enumerate(removed)):
                reasons.append("content_word_deleted")
    if cost > max(1, max_edit_ratio * max(1, len(src))):
        reasons.append("edit_budget")
    return list(dict.fromkeys(reasons))
