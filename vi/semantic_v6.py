"""Optional deterministic provider for the existing V5.6 safety wrapper."""
import re

from vi.semantic_v56 import SemanticV56, choose, safe_parts
from vi.semantic_v56_rules import cautious, pair_rule

_CITATION = re.compile(r'(?:^|[.!?]\s+)(?:Truy cập|Nguồn|Tham khảo|Xem thêm)\b')
_ACTOR = re.compile(
    r'\b(?:người|nhóm|đội|đoàn|ban|hội|gia đình|nhà trường|chính quyền|'
    r'công ty|doanh nghiệp|nhân viên|giáo viên|học sinh|sinh viên|nhà nghiên cứu|thiết bị|phần mềm|máy móc|công cụ|'
    r'các|những|mẹ|cha|bố|con|chúng|nó|ta|mình|bạn|cô|chú|bác)\b', re.I)


def _allow_subject(s):
    # A fronted time/place phrase may already be followed by a real subject.
    if not re.match(r'^(?:Qua (?:cuộc|đợt|quá trình|kết quả)|Trong (?:suốt )?quá trình|'
                    r'Dưới (?:tác động|ảnh hưởng|ánh sáng))\b', s):
        return False
    lead = s.split(' đã ', 1)[0]
    return not (_ACTOR.search(lead) or (lead.split() and lead.split()[-1][0].isupper()))


def _options(stage, s):
    if stage == "context":
        return [
            re.sub(r', (?:cho )?nên ', ', ', s, count=1),
            s.replace(" nên còn ", " mà còn ", 1),
            # Leave copula deletion to the narrower V5.6 local rule.
            s.replace(" thì bị ", " bị ", 1),
            re.sub(r'(\d) ((?:nâng|đưa) tổng\b)', r'\1, \2', s, count=1),
            s.replace(" nên làm cho ", " nên ", 1),
        ]
    if stage != "pair":
        raise ValueError("Unknown stage")
    rest = s.partition(" ")[2]
    return [s[:-1]+"?", s.replace(", (", " (", 1), s.replace(" cần ", " ", 1),
            "Để "+s[len("Phải để "):], rest[:1].upper()+rest[1:]]


def local_options(stage, s):
    if not s.strip() or re.search(r'[\n\r"“”«»\[\]]', s) or _CITATION.search(s):
        return None
    valid = set()
    for t in _options(stage, s):
        if t == s:
            continue
        if stage == "context":
            if cautious(s, s, [t])[0] == t:
                valid.add(t)
            continue
        kind = pair_rule(s, t)
        if kind in ("same", "review"):
            continue
        if kind == "subject_candidate" and not _allow_subject(s):
            continue
        if kind == "direct_question" and re.search(
                r'\b(?:cũng|là|tùy|là điều|là câu hỏi|vẫn là)\b', s.rsplit(". ", 1)[-1], re.I):
            continue
        if kind == "double_directive" and re.search(r' cần (?:thiết|cẩu|câu|sa|thơ|mẫn)\b', s, re.I):
            continue
        valid.add(t)
    return (s, valid.pop()) if len(valid) == 1 else None


def veto(s, reason):
    return ((reason == "period" and _CITATION.search(s))
            or (reason == "subject" and _ACTOR.search(s.split("cho thấy")[0])))


def replay(s, base, provider=local_options):
    t, reason = choose(s, base, provider)
    if t != base and (veto(s, reason) or safe_parts(s, t) is None):
        return base, "blocked"
    return t, reason


class SemanticV6:
    """Pass a local V4 pipeline. No API client, keys or gold references."""
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def process_paragraph(self, text, para_id="inference"):
        result = self.pipeline.process_paragraph(text, para_id=para_id)
        base = result["corrected_text"]
        target, reason = replay(text, base)
        if target == base:
            return result

        class Cached:
            def process_paragraph(self, text, para_id):
                return result

        updated = SemanticV56(Cached(), local_options).process_paragraph(text, para_id)
        for old, row in zip(result["selections"], updated["selections"]):
            if row["chosen"] != old["chosen"]:
                row["gen_source"] = "vi_v6_" + reason
        return updated
