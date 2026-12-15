"""Experimental local post-pass. Input pipeline must be V6."""
import re
from copy import deepcopy
from common.paragraph_merger import merge_sentence_spans
from common.sentence_splitter import split_sentences_with_spans as split
from vi.semantic_v56 import safe_parts


_SHIFT_CONTEXT = (
    r"\b(?:của|thuộc|phụ trách|bàn giao cho|nhân viên|nhân sự|công nhân|"
    r"trưởng|đổi|nhận|phân công|kíp trực)\s+")


_SHIFT = re.compile(_SHIFT_CONTEXT + r"(ca)(?=\s+đêm\b)", re.I)
_SHIFT_CHANGED = re.compile(_SHIFT_CONTEXT + r"(cả)(?=\s+đêm\b)", re.I)


def _restore_shift(source, base):
    # Restore only a precise accent substitution in a matching shift context.
    # Compare the ordered phrase slots, including existing duration phrases.
    pattern = re.compile(r"\b(?:ca|cả)(?=\s+đêm\b)", re.I)
    before = list(pattern.finditer(source))
    after = list(pattern.finditer(base))
    if len(before) != len(after):
        return base
    protected = {m.start(1) for m in _SHIFT.finditer(source)}
    targets = {m.start(1) for m in _SHIFT_CHANGED.finditer(base)}
    for a, b in reversed(list(zip(before, after))):
        if (a.start() in protected and b.start() in targets
                and b.group().casefold() == "cả"):
            base = base[:b.start()] + a.group() + base[b.end():]
    return base


def suggest(s, base):
    if base != s and _SHIFT.search(s):
        restored = _restore_shift(s, base)
        if restored != base and safe_parts(s, restored) is not None:
            return restored, "shift"
    if base != s or re.search(r'["“”«»()\[\]\n\r]', s):
        return base, "keep"
    t, why = s, "keep"
    if (re.fullmatch(r'Nguyên nhân (?:[\w-]+ ){1,15}là do (?:sự|việc|tình trạng|hiện tượng) [\w -]+\.', s)
            and s.count(" là ") == 1 and not re.search(r'\b(không|chưa|chẳng|có thể|phải|hay|hoặc)\b', s)):
        t, why = s.replace(" là do ", " là ", 1), "cause"
    elif re.fullmatch(r'Nhìn (?:những|các) [\w -]+ gợi (?:lên|cho) [\w -]+\.', s):
        lead, tail = s.split(" gợi ", 1)
        # The entire viewing action may be the subject of a later predicate.
        if (len(tail.split()) > 14 or re.search(
                r"\b(?:là|làm|giúp|khiến|có thể|trở thành|đòi hỏi|mang lại|khi|"
                r"vẫn|cũng|đang|đã|sẽ|nên|phải|không(?! khí\b)|chưa|thì|gợi)\b", tail)):
            return base, "ambiguous_subject"
        if not re.search(r'\b(tôi|ta|anh|chị|họ|em|mình|chúng|vẫn|đã|sẽ|đang|thì)\b', lead):
            t, why = s[5].upper() + s[6:], "subject"
    if t != s and safe_parts(s, t) is None:
        return base, "blocked"
    return t, why


class SemanticV61:
    def __init__(self, v6):
        self.v6 = v6

    def process_paragraph(self, text, para_id="inference"):
        result = self.v6.process_paragraph(text, para_id=para_id)
        target, reason = suggest(text, result["corrected_text"])
        if target == result["corrected_text"]:
            return result
        spans = split(text)
        rows = result["selections"]
        parts = safe_parts(text, target)
        if (parts is None or len(rows) != len(spans)
                or merge_sentence_spans(text, spans, [r["chosen"] for r in rows]) != result["corrected_text"]
                or any(r["source"] != text[a:b]
                       for r, (a, b) in zip(rows, spans))
                or merge_sentence_spans(text, spans, parts) != target):
            return result
        out = deepcopy(result)
        for row, part in zip(out["selections"], parts):
            if row["chosen"] != part:
                row.update(chosen=part, gen_source="vi_v61_" + reason)
                if reason != "shift":
                    row["eligible_alternatives"] += 1
        out["corrected_text"] = target
        return out
