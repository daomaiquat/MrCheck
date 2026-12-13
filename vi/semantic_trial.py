"""Conservative development-only checks for Vietnamese sentence candidates."""
import re
from vi.evaluation.grammar_edits import edit_tokens, rejection_reasons

# Require a specific nominal head and predicate. No generic preposition stripping.
_FRAMES = (
    r"Trong tình hình (?:kinh tế|xã hội|thị trường) (?:hiện tại|hiện nay) đòi hỏi ",
    r"Từ thực tế (?:sản xuất|giảng dạy|kinh doanh|triển khai)(?: của (?:địa phương|doanh nghiệp|đơn vị|cơ sở|ngành))? cho thấy ",
    r"Bằng sự (?:nỗ lực|cố gắng) (?:không ngừng |bền bỉ )?của (?:tập thể|đội ngũ|toàn thể) (?:giáo viên|nhân viên|cán bộ|kỹ sư) đã (?:đưa|giúp) ",
)


def subject_candidate(text, max_edit_ratio):
    for pattern in _FRAMES:
        match = re.match(pattern, text)
        if not match:
            continue
        rest = text.split(' ', 1)[1]
        proposed = rest[0].upper() + rest[1:]
        if not rejection_reasons(text, proposed, max_edit_ratio):
            return proposed
    return None


def semantic_risk(source, candidate):
    a, b = (tuple(t.casefold() for t in edit_tokens(s)) for s in (source, candidate))

    def count(tokens, phrase):
        words = tuple(phrase.split())
        return sum(tokens[i:i+len(words)] == words for i in range(len(tokens)))

    for phrase in ('bộ phận kho', 'kho còn đủ', 'kho vẫn còn', 'cho ca đêm', 'thi hỏng'):
        if count(a, phrase) > count(b, phrase):
            return 'protected_context'
    if (count(a, 'khi ho cò gáy') + count(a, 'khỉ ho cò gáy')
            > count(b, 'khi ho cò gáy') + count(b, 'khỉ ho cò gáy')):
        return 'idiom_damage'
    return None


# Small experimental lexicon. Preserve occurrences, including repeated terms.
_TERMS = tuple(tuple(s.split()) for s in (
    "token", "tokens", "linguistics", "algorithm", "dataset", "embedding",
    "thủy quyển", "thủy vực", "thủy năng", "vận tải thủy", "khí quyển",
    "thạch quyển", "sinh quyển", "thuần túy", "giam nhiệt", "bị giam trong",
))


def term_risk(source, candidate):
    if source == candidate:
        return None
    a, b = (tuple(t.casefold() for t in edit_tokens(s)) for s in (source, candidate))
    for term in _TERMS:
        def occurrences(seq):
            return sum(seq[i:i+len(term)] == term for i in range(len(seq)))
        if occurrences(a) > occurrences(b):
            return "protected_term:" + " ".join(term)
    return None
